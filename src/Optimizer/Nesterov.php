<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use InvalidArgumentException;

final class Nesterov implements CheckpointableOptimizer {
    private array $buffers = [];

    public function __construct(
        private readonly float $learningRate = 0.01,
        private readonly float $momentum = 0.9,
        private readonly float $weightDecay = 0.0,
        private readonly float $clipValue = 0.0,
    ) {
        if (!is_finite($learningRate) || $learningRate <= 0
            || !is_finite($momentum) || $momentum <= 0 || $momentum >= 1
            || !is_finite($weightDecay) || $weightDecay < 0
            || !is_finite($clipValue) || $clipValue < 0) {
            throw new InvalidArgumentException('Invalid Nesterov optimizer configuration.');
        }
    }

    public function update(int $layerIndex, array &$weights, array &$biases, array $dW, array $db): void {
        $buffer = $this->buffers[$layerIndex] ?? ['weights' => [], 'biases' => []];
        foreach ($dW as $row => $gradients) {
            foreach ($gradients as $column => $gradient) {
                $gradient = $this->clip($gradient) + $this->weightDecay * $weights[$row][$column];
                $velocity = $this->momentum * ($buffer['weights'][$row][$column] ?? 0.0) + $gradient;
                $buffer['weights'][$row][$column] = $velocity;
                $weights[$row][$column] -= $this->learningRate * ($gradient + $this->momentum * $velocity);
            }
        }
        foreach ($db as $column => $gradient) {
            $gradient = $this->clip($gradient);
            $velocity = $this->momentum * ($buffer['biases'][$column] ?? 0.0) + $gradient;
            $buffer['biases'][$column] = $velocity;
            $biases[$column] -= $this->learningRate * ($gradient + $this->momentum * $velocity);
        }
        $this->buffers[$layerIndex] = $buffer;
    }

    private function clip(float $gradient): float {
        return $this->clipValue > 0.0 ? max(-$this->clipValue, min($this->clipValue, $gradient)) : $gradient;
    }

    public function getConfig(): array {
        return [$this->learningRate, $this->momentum, $this->weightDecay, $this->clipValue];
    }

    public function getState(): array {
        return $this->buffers;
    }

    public function setState(array $state): void {
        $this->buffers = $state;
    }

    public function reset(): void {
        $this->buffers = [];
    }
}
