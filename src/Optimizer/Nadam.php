<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use Closure;
use InvalidArgumentException;

final class Nadam extends Adam {
    public function __construct(
        float $learningRate = 0.002,
        float $beta1 = 0.9,
        float $beta2 = 0.999,
        float $epsilon = 1e-8,
        float $clipValue = 0.0,
        private readonly float $momentumDecay = 0.004,
    ) {
        parent::__construct($learningRate, $beta1, $beta2, $epsilon, $clipValue);
        if (!is_finite($momentumDecay) || $momentumDecay < 0.0) {
            throw new InvalidArgumentException('Invalid Nadam momentum decay.');
        }
    }

    protected function stepRule(array &$state): Closure {
        $step = $state['step'];
        $mu = $this->beta1 * (1.0 - 0.5 * 0.96 ** ($step * $this->momentumDecay));
        $nextMu = $this->beta1 * (1.0 - 0.5 * 0.96 ** (($step + 1) * $this->momentumDecay));
        $product = ($state['mu_product'] ?? 1.0) * $mu;
        $state['mu_product'] = $product;
        $gradientFactor = (1.0 - $mu) / (1.0 - $product);
        $firstFactor = $nextMu / (1.0 - $product * $nextMu);
        $secondCorrection = 1.0 - $this->beta2 ** $step;

        return fn(float $first, float $second, float $gradient): float =>
            $this->learningRate * ($firstFactor * $first + $gradientFactor * $gradient)
            / (sqrt($second / $secondCorrection) + $this->epsilon);
    }

    public function getConfig(): array {
        return [...parent::getConfig(), $this->momentumDecay];
    }
}
