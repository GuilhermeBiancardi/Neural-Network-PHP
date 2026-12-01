<?php
declare(strict_types=1);

namespace NeuralNetwork\Activation;

use InvalidArgumentException;

final class PReLU implements ActivationInterface {
    /** @var list<float> */
    private array $slopes = [];

    public function __construct(private readonly float $initialSlope = 0.25) {
        if (!is_finite($initialSlope)) {
            throw new InvalidArgumentException('PReLU initial slope must be finite.');
        }
    }

    public function activate(array $input): array {
        $output = [];
        foreach ($input as $unit => $row) {
            $slope = $this->slopes[$unit] ?? $this->initialSlope;
            $output[] = array_map(fn(float $value) => $value > 0.0 ? $value : $slope * $value, $row);
        }
        return $output;
    }

    public function derivative(array $input): array {
        $gradient = [];
        foreach ($input as $unit => $row) {
            $slope = $this->slopes[$unit] ?? $this->initialSlope;
            $gradient[] = array_map(fn(float $value) => $value > 0.0 ? 1.0 : $slope, $row);
        }
        return $gradient;
    }

    public function slopeGradients(array $input, array $upstream): array {
        $gradients = [];
        foreach ($input as $unit => $row) {
            $sum = 0.0;
            foreach ($row as $sample => $value) {
                if ($value < 0.0) {
                    $sum += $value * $upstream[$unit][$sample];
                }
            }
            $gradients[] = $sum;
        }
        return $gradients;
    }

    public function getSlopes(int $units): array {
        return $this->slopes === [] ? array_fill(0, $units, $this->initialSlope) : $this->slopes;
    }

    public function setSlopes(array $slopes): void {
        $this->slopes = $slopes;
    }

    public function getConfig(): array {
        return [$this->initialSlope];
    }

    public function getName(): string {
        return 'prelu';
    }
}
