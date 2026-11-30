<?php
declare (strict_types = 1);

namespace NeuralNetwork\Layer;

use NeuralNetwork\Optimizer\OptimizerInterface;

class Dropout implements LayerInterface {
    private float $rate;
    private array $mask = [];

    public function __construct(float $rate = 0.5) {
        if (!is_finite($rate) || $rate < 0 || $rate >= 1) {
            throw new \InvalidArgumentException('Dropout rate must be in [0, 1).');
        }
        $this->rate = $rate;
    }

    public function forward(array $input, bool $training = false): array {
        return $this->forwardWithRandom($input, $training, null);
    }

    public function forwardWithRandom(array $input, bool $training, ?\Random\Randomizer $random): array {
        $this->mask = [];
        if (!$training || $this->rate === 0.0) {
            return $input;
        }

        $keepProbability = 1.0 - $this->rate;
        [$output, $this->mask] = $this->applyDropoutRecursive($input, 1.0 / $keepProbability, $keepProbability, $random);
        return $output;
    }

    private function applyDropoutRecursive(array $input, float $scale, float $keepProb, ?\Random\Randomizer $random): array {
        $output = [];
        $mask = [];
        foreach ($input as $key => $val) {
            if (is_array($val)) {
                [$outSub, $maskSub] = $this->applyDropoutRecursive($val, $scale, $keepProb, $random);
                $output[$key] = $outSub;
                $mask[$key] = $maskSub;
            } else {
                if (\NeuralNetwork\Helper\Initializer::uniform($random) < $keepProb) {
                    $output[$key] = $val * $scale;
                    $mask[$key] = $scale;
                } else {
                    $output[$key] = 0.0;
                    $mask[$key] = 0.0;
                }
            }
        }
        return [$output, $mask];
    }

    public function backward(array $outputGradient): array {
        // Apply mask to gradient
        return $this->mask === [] ? $outputGradient : $this->applyMask($outputGradient, $this->mask);
    }

    private function applyMask(array $grad, array $mask): array {
        $result = [];
        foreach ($grad as $key => $val) {
            if (is_array($val)) {
                $result[$key] = $this->applyMask($val, $mask[$key]);
            } else {
                $result[$key] = $val * $mask[$key];
            }
        }
        return $result;
    }

    public function updateParams(OptimizerInterface $optimizer, int $layerIndex): void {
        // No params
    }

    public function getParams(): array {
        return ['rate' => $this->rate];
    }

    public function setParams(array $params): void {
        $this->rate = $params['rate'];
    }

    public function getOutputShape(array $inputShape): array {
        return $inputShape;
    }
}
