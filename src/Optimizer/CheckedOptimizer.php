<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

use NeuralNetwork\Helper\TensorShape;

final class CheckedOptimizer implements OptimizerInterface {
    public function __construct(private readonly OptimizerInterface $optimizer) {}

    public function update(int $layerIndex, array &$weights, array &$biases, array $dW, array $db): void {
        if (TensorShape::of($weights, 'Weights') !== TensorShape::of($dW, 'Weight gradient')
            || TensorShape::of($biases, 'Biases') !== TensorShape::of($db, 'Bias gradient')) {
            throw new \InvalidArgumentException('Gradient and parameter shapes must match.');
        }
        $this->optimizer->update($layerIndex, $weights, $biases, $dW, $db);
        TensorShape::of($weights, 'Updated weights');
        TensorShape::of($biases, 'Updated biases');
    }

    public function reset(): void {
        $this->optimizer->reset();
    }
}
