<?php
declare(strict_types=1);

namespace NeuralNetwork\Activation;

final class Softsign implements ActivationInterface {
    public function activate(array $input): array {
        return array_map(fn(array $row) => array_map(fn(float $value) => $value / (1.0 + abs($value)), $row), $input);
    }

    public function derivative(array $input): array {
        return array_map(fn(array $row) => array_map(fn(float $value) => (1.0 / (1.0 + abs($value))) ** 2, $row), $input);
    }

    public function getName(): string {
        return 'softsign';
    }
}
