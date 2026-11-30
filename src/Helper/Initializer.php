<?php
declare (strict_types = 1);

namespace NeuralNetwork\Helper;

class Initializer {
    public static function xavier(int $inputSize, int $outputSize, ?\Random\Randomizer $random = null): float {
        $limit = sqrt(6 / ($inputSize + $outputSize));
        return (self::uniform($random)) * 2 * $limit - $limit;
    }

    public static function he(int $inputSize, ?\Random\Randomizer $random = null): float {
        $std = sqrt(2.0 / $inputSize);
        // Box-Muller transform for normal distribution
        $u1 = 1.0 - self::uniform($random);
        $u2 = self::uniform($random);
        $z = sqrt(-2.0 * log($u1)) * cos(2.0 * M_PI * $u2);
        return $z * $std;
    }
    public static function uniform(?\Random\Randomizer $random = null): float {
        $value = $random === null ? mt_rand() : $random->getInt(0, mt_getrandmax());
        return $value / (mt_getrandmax() + 1.0);
    }
}
