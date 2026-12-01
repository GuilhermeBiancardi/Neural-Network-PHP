<?php
declare(strict_types=1);

namespace NeuralNetwork\Scheduler;

use InvalidArgumentException;

final class ReduceLROnPlateau {
    private ?float $best = null;
    private int $stale = 0;

    public function __construct(
        private readonly float $factor = 0.5,
        private readonly int $patience = 2,
        private readonly float $minLearningRate = 1e-6,
        private readonly float $minDelta = 1e-4,
    ) {
        if (!is_finite($factor) || $factor <= 0.0 || $factor >= 1.0 || $patience < 0
            || !is_finite($minLearningRate) || $minLearningRate <= 0.0
            || !is_finite($minDelta) || $minDelta < 0.0) {
            throw new InvalidArgumentException('Invalid plateau scheduler configuration.');
        }
    }

    public function step(float $validationLoss, float $learningRate): float {
        if (!is_finite($validationLoss) || !is_finite($learningRate) || $learningRate <= 0.0) {
            throw new InvalidArgumentException('The scheduler requires a finite loss and a positive learning rate.');
        }
        if ($this->best === null || $validationLoss < $this->best - $this->minDelta) {
            $this->best = $validationLoss;
            $this->stale = 0;
            return $learningRate;
        }

        if (++$this->stale <= $this->patience) {
            return $learningRate;
        }

        $this->stale = 0;
        return min($learningRate, max($this->minLearningRate, $learningRate * $this->factor));
    }

    public function toArray(): array {
        return [
            'factor' => $this->factor, 'patience' => $this->patience,
            'min_learning_rate' => $this->minLearningRate, 'min_delta' => $this->minDelta,
            'best' => $this->best, 'stale' => $this->stale,
        ];
    }

    public static function fromArray(array $state): self {
        $scheduler = new self($state['factor'] ?? 0.0, $state['patience'] ?? -1,
            $state['min_learning_rate'] ?? 0.0, $state['min_delta'] ?? -1.0);
        $best = $state['best'] ?? null;
        $stale = $state['stale'] ?? null;
        if (($best !== null && ((!is_int($best) && !is_float($best)) || !is_finite($best)))
            || !is_int($stale) || $stale < 0 || $stale > $scheduler->patience || ($best === null && $stale !== 0)) {
            throw new InvalidArgumentException('Invalid plateau scheduler state.');
        }
        $scheduler->best = $best;
        $scheduler->stale = $stale;
        return $scheduler;
    }
}
