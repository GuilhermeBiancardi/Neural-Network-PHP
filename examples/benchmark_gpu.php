<?php
declare(strict_types=1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Helper\Matrix;
use NeuralNetwork\Layer\Dense;
use Random\Engine\Mt19937;
use Random\Randomizer;

function generateMatrix(int $rows, int $columns, Randomizer $random): array {
    $matrix = [];
    for ($i = 0; $i < $rows; $i++) {
        for ($j = 0; $j < $columns; $j++) {
            $matrix[$i][$j] = $random->getInt(-100, 100) / 100.0;
        }
    }
    return $matrix;
}

function measure(callable $operation, int $iterations = 5): array {
    $operation();
    memory_reset_peak_usage();
    $baseline = memory_get_usage();
    $times = [];
    for ($i = 0; $i < $iterations; $i++) {
        $start = hrtime(true);
        $operation();
        $times[] = (hrtime(true) - $start) / 1e6;
    }
    sort($times);
    return [$times[intdiv($iterations, 2)], (memory_get_peak_usage() - $baseline) / 1024];
}

function printMeasurement(string $label, callable $operation): void {
    [$milliseconds, $peakKiB] = measure($operation);
    printf("  %-16s %10.3f ms median, %10.1f KiB PHP peak above baseline\n", $label, $milliseconds, $peakKiB);
}

$backends = ['php'];
foreach (['tensor' => Matrix::isTensorAvailable(), 'rindow' => Matrix::isRindowAvailable(),
          'opencl' => Matrix::isGpuAvailable()] as $name => $available) {
    if ($available) {
        $backends[] = $name;
    }
}

printf("PHP %s | %s %s | backends: %s\n", PHP_VERSION, PHP_OS, php_uname('m'), implode(', ', $backends));
echo "Times include array conversions and device transfers. PHP memory excludes VRAM.\n";

$random = new Randomizer(new Mt19937(42));
$fixtures = [];
foreach ([10, 50, 100, 500] as $size) {
    $fixtures[$size] = [generateMatrix($size, $size, $random), generateMatrix($size, $size, $random)];
}
$inputs = generateMatrix(32, 128, $random);
$targets = generateMatrix(32, 10, $random);

foreach ($backends as $backend) {
    Matrix::setPreferredBackend($backend);
    echo "\n$backend — " . Matrix::getBackendInfo()['description'] . "\n";
    foreach ($fixtures as $size => [$left, $right]) {
        printMeasurement("GEMM {$size}x{$size}", fn() => Matrix::multiply($left, $right));
        printMeasurement("Add {$size}x{$size}", fn() => Matrix::add($left, $right));
        printMeasurement("Transpose $size", fn() => Matrix::transpose($left));
        printMeasurement("Hadamard $size", fn() => Matrix::hadamard($left, $right));
    }

    $random = new Randomizer(new Mt19937(42));
    $network = new NeuralNetwork([
        new Dense(128, 32, 'tanh', random: $random),
        new Dense(32, 10, 'linear', random: $random),
    ]);
    $network->configure(['optimizer' => 'adam', 'seed' => 42, 'batch_size' => 32]);
    printMeasurement('Inference (32)', fn() => $network->predict($inputs));
    printMeasurement('Train batch (32)', fn() => $network->train($inputs, $targets, 1));
}
Matrix::setPreferredBackend(null);
