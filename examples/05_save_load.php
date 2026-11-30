<?php
declare (strict_types = 1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Layer\Dense;

// XOR dataset
$inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
];
$targets = [
    [0],
    [1],
    [1],
    [0],
];

$layers = [
    new Dense(2, 8, 'relu'),
    new Dense(8, 1, 'sigmoid'),
];

$nn = new \NeuralNetwork($layers);
$nn->configure([
    'learning_rate' => 0.1,
    'optimizer' => 'adam',
    'loss' => 'mse',
]);

$nn->train($inputs, $targets, 3000, 0, true);

$modelPath = tempnam(sys_get_temp_dir(), 'nn-xor-');
if ($modelPath === false) {
    throw new RuntimeException('Could not create a temporary checkpoint.');
}
try {
    $nn->save($modelPath);
    echo "JSON model saved to $modelPath\n";

    $loaded = NeuralNetwork::load($modelPath);
    if ($nn->predict($inputs) !== $loaded->predict($inputs)) {
        throw new RuntimeException('Predictions changed after reloading the checkpoint.');
    }
    echo "Loaded model predictions:\n";
    foreach ($inputs as $input) {
        $out = $loaded->predict($input);
        echo "Input: [" . implode(', ', $input) . "] => Predicted: " . round($out[0]) . " (raw: " . $out[0] . ")\n";
    }
} finally {
    unlink($modelPath);
}
