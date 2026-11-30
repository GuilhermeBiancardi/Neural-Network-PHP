<?php
declare (strict_types = 1);

namespace NeuralNetwork\Layer;

use NeuralNetwork\Optimizer\OptimizerInterface;

class BatchNormalization implements LayerInterface {
    private int $numFeatures;
    private float $epsilon = 1e-8;
    private float $momentum = 0.9;

    // Learnable parameters
    private array $gamma; // Scale
    private array $beta; // Shift

    // Running stats for inference
    private array $runningMean;
    private array $runningVar;

    // Cache for backward
    private array $input;
    private array $xCentered;
    private array $xNorm;
    private array $mean;
    private array $var;
    private array $std;

    // Gradients
    private array $dGamma;
    private array $dBeta;

    public function __construct(int $numFeatures, float $momentum = 0.9) {
        if ($numFeatures < 1 || !is_finite($momentum) || $momentum < 0 || $momentum >= 1) {
            throw new \InvalidArgumentException('Invalid batch normalization configuration.');
        }
        $this->numFeatures = $numFeatures;
        $this->momentum = $momentum;

        $this->gamma = array_fill(0, $numFeatures, 1.0);
        $this->beta = array_fill(0, $numFeatures, 0.0);
        $this->runningMean = array_fill(0, $numFeatures, 0.0);
        $this->runningVar = array_fill(0, $numFeatures, 1.0);
    }

    public function forward(array $input, bool $training = false): array {
        // Input: [batch_size, num_features]
        $this->input = $input;
        $batchSize = count($input);

        if ($training) {
            // Calculate mean and var per feature
            $mean = array_fill(0, $this->numFeatures, 0.0);
            $var = array_fill(0, $this->numFeatures, 0.0);

            foreach ($input as $row) {
                for ($j = 0; $j < $this->numFeatures; $j++) {
                    $mean[$j] += $row[$j];
                }
            }
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $mean[$j] /= $batchSize;
            }

            foreach ($input as $row) {
                for ($j = 0; $j < $this->numFeatures; $j++) {
                    $var[$j] += ($row[$j] - $mean[$j]) ** 2;
                }
            }
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $var[$j] /= $batchSize;
                if (!is_finite($mean[$j]) || !is_finite($var[$j])) {
                    throw new \RuntimeException('Batch normalization statistics overflow.');
                }
            }

            $this->mean = $mean;
            $this->var = $var;

            // Update running stats
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $this->runningMean[$j] = $this->momentum * $this->runningMean[$j] + (1 - $this->momentum) * $mean[$j];
                $this->runningVar[$j] = $this->momentum * $this->runningVar[$j] + (1 - $this->momentum) * $var[$j];
            }
        } else {
            $mean = $this->runningMean;
            $var = $this->runningVar;
        }

        // Normalize
        $output = [];
        $this->xCentered = [];
        $this->xNorm = [];
        $this->std = [];

        for ($j = 0; $j < $this->numFeatures; $j++) {
            $this->std[$j] = sqrt($var[$j] + $this->epsilon);
        }

        for ($i = 0; $i < $batchSize; $i++) {
            $row = [];
            $xCenteredRow = [];
            $xNormRow = [];
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $xc = $input[$i][$j] - $mean[$j];
                $xn = $xc / $this->std[$j];
                $y = $this->gamma[$j] * $xn + $this->beta[$j];

                $row[$j] = $y;
                $xCenteredRow[$j] = $xc;
                $xNormRow[$j] = $xn;
            }
            $output[] = $row;
            $this->xCentered[] = $xCenteredRow;
            $this->xNorm[] = $xNormRow;
        }

        return $output;
    }

    public function backward(array $outputGradient): array {
        // outputGradient: [batch_size, num_features]
        $batchSize = count($outputGradient);
        $dGamma = array_fill(0, $this->numFeatures, 0.0);
        $dBeta = array_fill(0, $this->numFeatures, 0.0);
        $dxNorm = [];

        for ($i = 0; $i < $batchSize; $i++) {
            $dxNormRow = [];
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $dout = $outputGradient[$i][$j];
                $dGamma[$j] += $dout * $this->xNorm[$i][$j];
                $dBeta[$j] += $dout;
                $dxNormRow[$j] = $dout * $this->gamma[$j];
            }
            $dxNorm[] = $dxNormRow;
        }

        $this->dGamma = $dGamma;
        $this->dBeta = $dBeta;
        $dx = [];

        // Precalc sums
        $sumDxNorm = array_fill(0, $this->numFeatures, 0.0);
        $sumDxNormXNorm = array_fill(0, $this->numFeatures, 0.0);

        for ($i = 0; $i < $batchSize; $i++) {
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $sumDxNorm[$j] += $dxNorm[$i][$j];
                $sumDxNormXNorm[$j] += $dxNorm[$i][$j] * $this->xNorm[$i][$j];
            }
        }

        for ($i = 0; $i < $batchSize; $i++) {
            for ($j = 0; $j < $this->numFeatures; $j++) {
                $stdInv = 1.0 / $this->std[$j];
                $term1 = $batchSize * $dxNorm[$i][$j];
                $term2 = $sumDxNorm[$j];
                $term3 = $this->xNorm[$i][$j] * $sumDxNormXNorm[$j];

                $dx[$i][$j] = ($stdInv / $batchSize) * ($term1 - $term2 - $term3);
            }
        }

        return $dx;
    }

    public function updateParams(OptimizerInterface $optimizer, int $layerIndex): void {
        $gammaMatrix = [$this->gamma]; // 1 x features
        $dGammaMatrix = [$this->dGamma];

        // We can pass Gamma as weights (1 row) and Beta as biases.
        $optimizer->update($layerIndex, $gammaMatrix, $this->beta, $dGammaMatrix, $this->dBeta);

        $this->gamma = $gammaMatrix[0];
    }

    public function getParams(): array {
        return [
            'num_features' => $this->numFeatures,
            'momentum' => $this->momentum,
            'gamma' => $this->gamma,
            'beta' => $this->beta,
            'running_mean' => $this->runningMean,
            'running_var' => $this->runningVar,
        ];
    }

    public function setParams(array $params): void {
        $this->numFeatures = $params['num_features'] ?? count($params['gamma']);
        $this->momentum = $params['momentum'] ?? 0.9;
        $this->gamma = $params['gamma'];
        $this->beta = $params['beta'];
        $this->runningMean = $params['running_mean'];
        $this->runningVar = $params['running_var'];
    }

    public function getOutputShape(array $inputShape): array {
        if (count($inputShape) !== 2 || $inputShape[1] !== $this->numFeatures) {
            throw new \InvalidArgumentException("BatchNormalization expects {$this->numFeatures} features.");
        }
        return $inputShape;
    }
}
