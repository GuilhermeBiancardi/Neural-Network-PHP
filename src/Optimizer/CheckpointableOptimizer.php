<?php
declare(strict_types=1);

namespace NeuralNetwork\Optimizer;

interface CheckpointableOptimizer extends OptimizerInterface {
    /** Constructor arguments in positional order. */
    public function getConfig(): array;

    public function getState(): array;

    public function setState(array $state): void;
}
