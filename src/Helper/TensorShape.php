<?php
declare(strict_types=1);

namespace NeuralNetwork\Helper;

use InvalidArgumentException;

final class TensorShape {
    public static function of(mixed $value, string $name = 'Tensor'): array {
        if (!is_array($value)) {
            if ((!is_int($value) && !is_float($value)) || !is_finite($value)) {
                throw new InvalidArgumentException("$name must contain finite numbers.");
            }
            return [];
        }
        if ($value === [] || !array_is_list($value)) {
            throw new InvalidArgumentException("$name must be a non-empty list.");
        }
        if (!is_array($value[0])) {
            foreach ($value as $item) {
                if ((!is_int($item) && !is_float($item)) || !is_finite($item)) {
                    throw new InvalidArgumentException("$name must contain finite numbers.");
                }
            }
            return [count($value)];
        }
        $shape = self::of($value[0], $name);
        foreach ($value as $index => $item) {
            if ($index > 0 && self::of($item, $name) !== $shape) {
                throw new InvalidArgumentException("$name must be rectangular.");
            }
        }
        return [count($value), ...$shape];
    }
}
