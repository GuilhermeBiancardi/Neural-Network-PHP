<?php
declare (strict_types = 1);

namespace NeuralNetwork\Layer;

use NeuralNetwork\Activation\ActivationInterface;
use NeuralNetwork\Activation\ELU;
use NeuralNetwork\Activation\Gelu;
use NeuralNetwork\Activation\HardSigmoid;
use NeuralNetwork\Activation\HardSwish;
use NeuralNetwork\Activation\HardTanh;
use NeuralNetwork\Activation\LeakyRelu;
use NeuralNetwork\Activation\Linear;
use NeuralNetwork\Activation\Mish;
use NeuralNetwork\Activation\PReLU;
use NeuralNetwork\Activation\Relu;
use NeuralNetwork\Activation\Sigmoid;
use NeuralNetwork\Activation\SiLU;
use NeuralNetwork\Activation\Softmax;
use NeuralNetwork\Activation\Softplus;
use NeuralNetwork\Activation\Softsign;
use NeuralNetwork\Activation\Tanh;
use NeuralNetwork\Helper\Initializer;
use NeuralNetwork\Helper\Matrix;
use NeuralNetwork\Optimizer\OptimizerInterface;

class Dense implements LayerInterface {
    private int $inputSize;
    private int $outputSize;
    private ActivationInterface $activation;

    /** @var array<int, array<int, float>> */
    private array $weights = [];
    /** @var array<int, float> */
    private array $biases = [];

    // Cache for backward pass
    private array $input = [];
    private array $output = []; // Z (before activation)
    private array $activatedOutput = []; // A

    // Gradients
    private array $dW = [];
    private array $db = [];
    private array $slopeGradients = [];

    public function __construct(int $inputSize, int $outputSize, $activation = null, string $init = 'xavier', ?\Random\Randomizer $random = null) {
        if (min($inputSize, $outputSize) < 1 || !in_array($init, ['xavier', 'he'], true)) {
            throw new \InvalidArgumentException('Dense requires positive sizes and a valid initializer.');
        }
        $this->inputSize = $inputSize;
        $this->outputSize = $outputSize;

        if (is_string($activation)) {
            $map = [
                'relu' => Relu::class,
                'prelu' => PReLU::class,
                'softplus' => Softplus::class,
                'mish' => Mish::class,
                'softsign' => Softsign::class,
                'elu' => ELU::class,
                'leaky-relu' => LeakyRelu::class,
                'sigmoid' => Sigmoid::class,
                'silu' => SiLU::class,
                'swish' => SiLU::class,
                'tanh' => Tanh::class,
                'softmax' => Softmax::class,
                'linear' => Linear::class,
                'gelu' => Gelu::class,
                'hardsigmoid' => HardSigmoid::class,
                'hardswish' => HardSwish::class,
                'hardtanh' => HardTanh::class,
            ];
            $class = $map[strtolower($activation)] ?? null;
            if ($class === null) {
                throw new \InvalidArgumentException("Unsupported activation: $activation");
            }
            $this->activation = new $class();
        } else {
            $this->activation = $activation instanceof PReLU ? clone $activation : ($activation ?? new Sigmoid());
        }

        $this->initParams($init, $random);
    }

    public function __clone() {
        if ($this->activation instanceof PReLU) {
            $this->activation = clone $this->activation;
        }
    }

    private function initParams(string $method, ?\Random\Randomizer $random): void {
        $this->weights = [];
        $this->biases = [];

        for ($j = 0; $j < $this->outputSize; $j++) {
            $this->weights[$j] = [];
            for ($k = 0; $k < $this->inputSize; $k++) {
                if ($method === 'he' || $this->activation instanceof Relu) {
                    $this->weights[$j][$k] = Initializer::he($this->inputSize, $random);
                } else {
                    $this->weights[$j][$k] = Initializer::xavier($this->inputSize, $this->outputSize, $random);
                }
            }
            $this->biases[$j] = 0.0;
        }
    }

    public function forward(array $input, bool $training = false): array {
        $this->activatedOutput = $this->activation->activate($this->linearOutput($input));
        return Matrix::transpose($this->activatedOutput);
    }

    public function supportsClassification(): bool {
        return $this->activation instanceof Softmax || $this->activation instanceof Linear;
    }

    public function forwardLogits(array $input): array {
        return Matrix::transpose($this->linearOutput($input));
    }

    private function linearOutput(array $input): array {
        // Input: (batch_size x input_size)
        $this->input = Matrix::transpose($input); // (input_size x batch_size)

        $z = Matrix::multiply($this->weights, $this->input); // (output_size x batch_size)

        // Add bias
        $batchSize = count($z[0]);
        for ($r = 0; $r < count($z); $r++) {
            for ($c = 0; $c < $batchSize; $c++) {
                $z[$r][$c] += $this->biases[$r];
            }
        }

        $this->output = $z;
        return $z;
    }

    public function backward(array $outputGradient): array {
        // outputGradient: (batch_size x output_size)
        $outputGradientT = Matrix::transpose($outputGradient); // (output_size x batch_size)

        if ($this->activation instanceof PReLU) {
            $this->slopeGradients = $this->activation->slopeGradients($this->output, $outputGradientT);
        }
        $dZ = $this->activation instanceof Softmax
            ? $this->activation->backward($this->activatedOutput, $outputGradientT)
            : Matrix::hadamard($outputGradientT, $this->activation->derivative($this->output));
        return $this->backwardLinear($dZ);
    }

    public function backwardLogits(array $gradient): array {
        return $this->backwardLinear(Matrix::transpose($gradient));
    }

    private function backwardLinear(array $dZ): array {
        // dW = dZ * input^T
        $inputT = Matrix::transpose($this->input);
        $this->dW = Matrix::multiply($dZ, $inputT);

        $this->db = array_map(array_sum(...), $dZ);

        // Gradient w.r.t input
        $weightsT = Matrix::transpose($this->weights);
        $dInput = Matrix::multiply($weightsT, $dZ);
        return Matrix::transpose($dInput);
    }

    public function updateParams(OptimizerInterface $optimizer, int $layerIndex): void {
        if ($this->activation instanceof PReLU) {
            // Treat slopes like biases so weight decay does not apply to them.
            $parameters = [...$this->biases, ...$this->activation->getSlopes($this->outputSize)];
            $optimizer->update($layerIndex, $this->weights, $parameters, $this->dW, [...$this->db, ...$this->slopeGradients]);
            $this->biases = array_slice($parameters, 0, $this->outputSize);
            $this->activation->setSlopes(array_slice($parameters, $this->outputSize));
            return;
        }
        $optimizer->update($layerIndex, $this->weights, $this->biases, $this->dW, $this->db);
    }

    public function getParams(): array {
        return [
            'weights' => $this->weights,
            'biases' => $this->biases,
            'activation' => get_class($this->activation),
            'activation_options' => method_exists($this->activation, 'getConfig') ? $this->activation->getConfig() : [],
            'input_size' => $this->inputSize,
            'output_size' => $this->outputSize,
            ...($this->activation instanceof PReLU ? ['activation_slopes' => $this->activation->getSlopes($this->outputSize)] : []),
        ];
    }

    public function setParams(array $params): void {
        $this->weights = $params['weights'];
        $this->biases = $params['biases'];
        $this->inputSize = $params['input_size'];
        $this->outputSize = $params['output_size'];

        // Restore activation function
        $activationClass = $params['activation'];
        $options = $params['activation_options'] ?? [];
        if (!isset($this->activation) || get_class($this->activation) !== $activationClass
            || (method_exists($this->activation, 'getConfig') && $this->activation->getConfig() !== $options)) {
            $this->activation = new $activationClass(...$options);
        }
        if ($this->activation instanceof PReLU) {
            $this->activation->setSlopes($params['activation_slopes'] ?? []);
        }
    }

    public function getOutputShape(array $inputShape): array {
        // Input shape: [batch_size, input_size]
        if (count($inputShape) !== 2 || $inputShape[1] !== $this->inputSize) {
            throw new \InvalidArgumentException("Dense expects {$this->inputSize} input features.");
        }
        return [$inputShape[0], $this->outputSize];
    }
}
?>
