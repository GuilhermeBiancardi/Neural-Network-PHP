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

$optimizers = [
    'sgd' => ['optimizer' => 'sgd'],
    'sgd_momentum' => ['optimizer' => 'sgd', 'momentum' => 0.9],
    'nesterov' => ['optimizer' => 'nesterov', 'momentum' => 0.9],
    'adam' => ['optimizer' => 'adam'],
    'nadam' => ['optimizer' => 'nadam'],
    'radam' => ['optimizer' => 'radam'],
    'rmsprop' => ['optimizer' => 'rmsprop'],
    'adagrad' => ['optimizer' => 'adagrad'],
];
foreach ($optimizers as $opt => $options) {
    $random = new Random\Randomizer(new Random\Engine\Mt19937(42));
    $layers = [
        new Dense(2, 4, 'tanh', random: $random),
        new Dense(4, 1, 'sigmoid', random: $random),
    ];
    $nn = new \NeuralNetwork($layers);
    $nn->configure($options + [
        'learning_rate' => 0.1,
        'seed' => 42,
        'loss' => 'mse',
    ]);
    echo "Training with optimizer: $opt\n";
    $nn->train($inputs, $targets, 3000, 0, true);
    // Evaluate loss after training
    $output = [];
    foreach ($inputs as $inp) {
        $output[] = $nn->predict($inp);
    }
    // Simple mean squared error calculation
    $mse = 0.0;
    foreach ($output as $i => $pred) {
        $mse += ($pred[0] - $targets[$i][0]) ** 2;
    }
    $mse /= count($targets);
    echo "Final MSE for $opt: $mse\n\n";
}
?>
