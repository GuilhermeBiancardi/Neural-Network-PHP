<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use InvalidArgumentException;
use RuntimeException;

final class Adagrad implements CheckpointableOptimizer {
    private array $accumulators = [];

    public function __construct(
        private readonly float $learningRate = 0.01,
        private readonly float $epsilon = 1e-10,
    ) {
        if (!is_finite($learningRate) || $learningRate <= 0.0 || !is_finite($epsilon) || $epsilon <= 0.0) {
            throw new InvalidArgumentException('Invalid Adagrad optimizer configuration.');
        }
    }

    public function update(int $layerIndex, array &$weights, array &$biases, array $dW, array $db): void {
        $state = $this->accumulators[$layerIndex] ?? ['weights' => [], 'biases' => []];
        foreach ($dW as $row => $gradients) {
            foreach ($gradients as $column => $gradient) {
                $sum = ($state['weights'][$row][$column] ?? 0.0) + $gradient ** 2;
                $weights[$row][$column] -= $this->delta($gradient, $sum);
                $state['weights'][$row][$column] = $sum;
            }
        }
        foreach ($db as $index => $gradient) {
            $sum = ($state['biases'][$index] ?? 0.0) + $gradient ** 2;
            $biases[$index] -= $this->delta($gradient, $sum);
            $state['biases'][$index] = $sum;
        }
        $this->accumulators[$layerIndex] = $state;
    }

    private function delta(float $gradient, float $sum): float {
        if (!is_finite($sum)) {
            throw new RuntimeException('Adagrad accumulator overflow.');
        }
        return $this->learningRate * ($gradient / (sqrt($sum) + $this->epsilon));
    }

    public function getConfig(): array {
        return [$this->learningRate, $this->epsilon];
    }

    public function getState(): array {
        return $this->accumulators;
    }

    public function setState(array $state): void {
        $this->accumulators = $state;
    }

    public function reset(): void {
        $this->accumulators = [];
    }
}
