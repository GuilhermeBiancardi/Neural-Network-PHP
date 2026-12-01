<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use Closure;
use InvalidArgumentException;

class Adam implements CheckpointableOptimizer {
    private array $state = [];

    public function __construct(
        protected readonly float $learningRate = 0.001,
        protected readonly float $beta1 = 0.9,
        protected readonly float $beta2 = 0.999,
        protected readonly float $epsilon = 1e-8,
        private readonly float $clipValue = 0.0
    ) {
        if (!is_finite($learningRate) || $learningRate <= 0 || !is_finite($epsilon) || $epsilon <= 0
            || !is_finite($beta1) || $beta1 < 0 || $beta1 >= 1
            || !is_finite($beta2) || $beta2 < 0 || $beta2 >= 1
            || !is_finite($clipValue) || $clipValue < 0) {
            throw new InvalidArgumentException('Invalid Adam optimizer configuration.');
        }
    }

    public function update(int $layerIndex, array &$weights, array &$biases, array $dW, array $db): void {
        $state = $this->state[$layerIndex] ?? ['step' => 0, 'weights' => [], 'biases' => []];
        $state['step']++;
        $rule = $this->stepRule($state);

        foreach ($dW as $row => $gradients) {
            foreach ($gradients as $column => $gradient) {
                $moments = &$state['weights'][$row][$column];
                $weights[$row][$column] = $this->decayWeight($weights[$row][$column], $this->learningRate)
                    - $this->delta($gradient, $moments, $rule);
            }
        }
        foreach ($db as $index => $gradient) {
            $moments = &$state['biases'][$index];
            $biases[$index] -= $this->delta($gradient, $moments, $rule);
        }
        unset($moments);
        $this->state[$layerIndex] = $state;
    }

    protected function decayWeight(float $weight, float $learningRate): float {
        return $weight;
    }

    /** @param array{step: int} $state */
    protected function stepRule(array &$state): Closure {
        $firstCorrection = 1.0 - $this->beta1 ** $state['step'];
        $secondCorrection = 1.0 - $this->beta2 ** $state['step'];
        return fn(float $first, float $second, float $gradient): float =>
            $this->learningRate * ($first / $firstCorrection) / (sqrt($second / $secondCorrection) + $this->epsilon);
    }

    private function delta(float $gradient, ?array &$moments, Closure $rule): float {
        if ($this->clipValue > 0) {
            $gradient = max(-$this->clipValue, min($this->clipValue, $gradient));
        }
        [$first, $second] = $moments ?? [0.0, 0.0];
        $first = $this->beta1 * $first + (1.0 - $this->beta1) * $gradient;
        $second = $this->beta2 * $second + (1.0 - $this->beta2) * $gradient ** 2;
        $moments = [$first, $second];
        if (!is_finite($second)) {
            throw new \RuntimeException('Adam moment overflow.');
        }

        return $rule($first, $second, $gradient);
    }

    public function getConfig(): array {
        return [$this->learningRate, $this->beta1, $this->beta2, $this->epsilon, $this->clipValue];
    }

    public function getState(): array {
        return $this->state;
    }

    public function setState(array $state): void {
        $this->state = $state;
    }

    public function reset(): void {
        $this->state = [];
    }
}
