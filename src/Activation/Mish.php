<?php
declare(strict_types=1);

namespace NeuralNetwork\Activation;

final class Mish implements ActivationInterface {
    public function activate(array $input): array {
        return array_map(
            fn(array $row) => array_map(fn(float $value) => $value * tanh(self::softplus($value)), $row),
            $input
        );
    }

    public function derivative(array $input): array {
        return array_map(fn(array $row) => array_map(function (float $value): float {
            $tanh = tanh(self::softplus($value));
            $exp = exp(-abs($value));
            $sigmoid = ($value < 0.0 ? $exp : 1.0) / (1.0 + $exp);
            return $tanh + ($value * $sigmoid) * (1.0 - $tanh ** 2);
        }, $row), $input);
    }

    private static function softplus(float $value): float {
        return max(0.0, $value) + log1p(exp(-abs($value)));
    }

    public function getName(): string {
        return 'mish';
    }
}
