<?php
declare(strict_types=1);

namespace NeuralNetwork\Activation;

final class Softplus implements ActivationInterface {
    public function activate(array $input): array {
        return array_map(
            fn(array $row) => array_map(fn(float $value) => max(0.0, $value) + log1p(exp(-abs($value))), $row),
            $input
        );
    }

    public function derivative(array $input): array {
        return array_map(fn(array $row) => array_map(function (float $value): float {
            $exponential = exp(-abs($value));
            return ($value < 0.0 ? $exponential : 1.0) / (1.0 + $exponential);
        }, $row), $input);
    }

    public function getName(): string {
        return 'softplus';
    }
}
