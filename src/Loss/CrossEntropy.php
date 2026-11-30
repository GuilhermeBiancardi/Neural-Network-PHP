<?php
declare(strict_types=1);

namespace NeuralNetwork\Loss;

use InvalidArgumentException;
use NeuralNetwork\Helper\TensorShape;

class CrossEntropy implements LossFunctionInterface {
    public function __construct(private readonly bool $fromLogits = false) {}

    public function fromLogits(): bool {
        return $this->fromLogits;
    }

    public function validateTargets(array $target): void {
        $shape = TensorShape::of($target);
        if (count($shape) !== 2 || $shape[1] < 2) {
            throw new InvalidArgumentException('Cross-entropy requires at least two classes.');
        }
        foreach ($target as $row) {
            if (min($row) < 0 || abs(array_sum($row) - 1.0) > 1e-8) {
                throw new InvalidArgumentException('Each cross-entropy target must be a probability distribution.');
            }
        }
    }

    public function calculate(array $output, array $target): float {
        $this->validate($output, $target);
        $sum = 0.0;
        foreach ($output as $i => $row) {
            if ($this->fromLogits) {
                $max = max($row);
                $logSum = log(array_sum(array_map(fn($value) => exp($value - $max), $row)));
                foreach ($row as $j => $value) {
                    if ($target[$i][$j] > 0) {
                        $sum += $target[$i][$j] * ($logSum - ($value - $max));
                    }
                }
            } else {
                foreach ($row as $j => $value) {
                    $sum -= $target[$i][$j] * log(max(1e-15, $value));
                }
            }
        }
        return $sum / count($output);
    }

    public function calculateGradient(array $output, array $target): array {
        $this->validate($output, $target);
        $batchSize = count($output);
        $gradient = [];
        foreach ($output as $i => $row) {
            if ($this->fromLogits) {
                $max = max($row);
                $exp = array_map(fn($value) => exp($value - $max), $row);
                $sum = array_sum($exp);
                $targetSum = array_sum($target[$i]);
                foreach ($exp as $j => $value) {
                    $gradient[$i][$j] = ($value / $sum * $targetSum - $target[$i][$j]) / $batchSize;
                }
            } else {
                foreach ($row as $j => $value) {
                    $gradient[$i][$j] = $value > 1e-15 ? -$target[$i][$j] / ($value * $batchSize) : 0.0;
                }
            }
        }
        return $gradient;
    }

    private function validate(array $output, array $target): void {
        $this->validateTargets($target);
        if (TensorShape::of($output) !== TensorShape::of($target)) {
            throw new InvalidArgumentException('Cross-entropy outputs and targets must have the same shape.');
        }
        if (!$this->fromLogits) {
            foreach ($output as $row) {
                if (min($row) < 0 || abs(array_sum($row) - 1.0) > 1e-6) {
                    throw new InvalidArgumentException('Cross-entropy outputs must be probability distributions.');
                }
            }
        }
    }
}
