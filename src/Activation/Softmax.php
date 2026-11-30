<?php
declare (strict_types = 1);

namespace NeuralNetwork\Activation;

class Softmax implements ActivationInterface {
    public function activate(array $input): array {
        $result = [];
        // Input is (Features x BatchSize)
        // We apply Softmax column-wise (per sample)
        $cols = count($input[0]);
        $rows = count($input);

        for ($j = 0; $j < $cols; $j++) {
            $col = [];
            for ($i = 0; $i < $rows; $i++) {
                $col[] = $input[$i][$j];
            }

            $max = max($col); // Stability
            $sum = 0.0;
            $exp = [];
            foreach ($col as $val) {
                $e = exp($val - $max);
                $exp[] = $e;
                $sum += $e;
            }

            for ($i = 0; $i < $rows; $i++) {
                $result[$i][$j] = $exp[$i] / $sum;
            }
        }
        return $result;
    }

    public function derivative(array $input): array {
        throw new \LogicException('Softmax has a Jacobian. Use backward() with an upstream gradient.');
    }

    public function backward(array $probabilities, array $gradient): array {
        $result = $gradient;
        for ($sample = 0; $sample < count($probabilities[0]); $sample++) {
            $dot = 0.0;
            foreach ($probabilities as $class => $row) {
                $dot += $row[$sample] * $gradient[$class][$sample];
            }
            foreach ($probabilities as $class => $row) {
                $result[$class][$sample] = $row[$sample] * ($gradient[$class][$sample] - $dot);
            }
        }
        return $result;
    }

    public function getName(): string {
        return 'softmax';
    }
}
