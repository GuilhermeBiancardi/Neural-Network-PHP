<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use Closure;

final class RAdam extends Adam {
    protected function stepRule(array &$state): Closure {
        $step = $state['step'];
        $firstCorrection = 1.0 - $this->beta1 ** $step;
        $beta2Power = $this->beta2 ** $step;
        $secondCorrection = 1.0 - $beta2Power;
        $rhoInfinite = 2.0 / (1.0 - $this->beta2) - 1.0;
        $rho = $rhoInfinite - 2.0 * $step * $beta2Power / $secondCorrection;
        $rate = $this->learningRate / $firstCorrection;

        if ($rho <= 5.0) {
            return fn(float $first, float $second, float $gradient): float => $rate * $first;
        }

        $rectification = sqrt(
            (($rho - 4.0) / ($rhoInfinite - 4.0))
            * (($rho - 2.0) / ($rhoInfinite - 2.0))
            * ($rhoInfinite / $rho)
        );
        $adaptedRate = $rate * $rectification * sqrt($secondCorrection);
        return fn(float $first, float $second, float $gradient): float =>
            $adaptedRate * $first / (sqrt($second) + $this->epsilon);
    }
}
