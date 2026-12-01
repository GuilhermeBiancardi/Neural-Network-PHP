<?php
declare(strict_types=1);

namespace NeuralNetwork\Activation;

final class SiLU implements ActivationInterface {
    public function activate(array $input): array {
        return array_map(
            fn(array $row) => array_map(fn(float $value) => $value * self::sigmoid($value), $row),
            $input
        );
    }

    public function derivative(array $input): array {
        return array_map(fn(array $row) => array_map(function (float $value): float {
            $sigmoid = self::sigmoid($value);
            return $sigmoid * (1.0 + $value * (1.0 - $sigmoid));
        }, $row), $input);
    }

    private static function sigmoid(float $value): float {
        $exponential = exp(-abs($value));
        return ($value < 0.0 ? $exponential : 1.0) / (1.0 + $exponential);
    }

    public function getName(): string {
        return 'silu';
    }
}
