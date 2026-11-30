<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use InvalidArgumentException;

class AdamW extends Adam {
    public function __construct(
        float $learningRate = 0.001,
        float $beta1 = 0.9,
        float $beta2 = 0.999,
        float $epsilon = 1e-8,
        private readonly float $weightDecay = 0.01,
        float $clipValue = 0.0
    ) {
        parent::__construct($learningRate, $beta1, $beta2, $epsilon, $clipValue);
        if (!is_finite($weightDecay) || $weightDecay < 0) {
            throw new InvalidArgumentException('Invalid AdamW weight decay.');
        }
    }

    protected function decayWeight(float $weight, float $learningRate): float {
        return $weight * (1.0 - $learningRate * $this->weightDecay);
    }

    public function getConfig(): array {
        [$rate, $beta1, $beta2, $epsilon, $clip] = parent::getConfig();
        return [$rate, $beta1, $beta2, $epsilon, $this->weightDecay, $clip];
    }
}
