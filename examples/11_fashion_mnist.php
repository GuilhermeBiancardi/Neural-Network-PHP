<?php
declare(strict_types=1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Helper\Metrics;
use NeuralNetwork\Layer\Dense;
use NeuralNetwork\Layer\Flatten;
use NeuralNetwork\Scheduler\ReduceLROnPlateau;
use Random\Engine\Mt19937;
use Random\Randomizer;

const FASHION_MNIST_URL = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/';
const FASHION_MNIST_FILES = [
    'train-images-idx3-ubyte.gz' => '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz' => '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz' => 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz' => 'bb300cfdad3c16e7a12a480ee83cd310',
];
const FASHION_CLASSES = ['Camiseta', 'Calça', 'Suéter', 'Vestido', 'Casaco', 'Sandália', 'Camisa', 'Tênis', 'Bolsa', 'Bota'];
const IMAGE_SIDE = 28;
const IMAGE_PIXELS = IMAGE_SIDE * IMAGE_SIDE;
const BATCH_SIZE = 32;

function readIntegerOption(array $options, string $key, int $default, int $max): int {
    $value = filter_var($options[$key] ?? $default, FILTER_VALIDATE_INT, [
        'options' => ['min_range' => 1, 'max_range' => $max],
    ]);
    if ($value === false) {
        throw new InvalidArgumentException("--$key deve ser um inteiro entre 1 e $max.");
    }
    return $value;
}

function prepareDataset(string $directory): void {
    if (!is_dir($directory) && !@mkdir($directory, 0755, true) && !is_dir($directory)) {
        throw new RuntimeException("Não foi possível criar a pasta $directory.");
    }

    foreach (FASHION_MNIST_FILES as $filename => $checksum) {
        $destination = $directory . DIRECTORY_SEPARATOR . $filename;
        if (is_file($destination) && @md5_file($destination) === $checksum) {
            continue;
        }

        $temporary = @tempnam($directory, '.fashion-mnist-');
        if ($temporary === false) {
            throw new RuntimeException("Não foi possível criar um arquivo temporário em $directory.");
        }
        try {
            echo "Baixando $filename...\n";
            $context = stream_context_create(['http' => ['timeout' => 60]]);
            if (!@copy(FASHION_MNIST_URL . $filename, $temporary, $context)) {
                throw new RuntimeException("Falha ao baixar $filename. Confira a conexão ou informe --data-dir com os arquivos oficiais.");
            }
            if (@md5_file($temporary) !== $checksum) {
                throw new RuntimeException("O arquivo baixado $filename falhou na verificação de integridade.");
            }
            if (!@rename($temporary, $destination)) {
                throw new RuntimeException("Não foi possível gravar $destination.");
            }
        } finally {
            if (is_file($temporary)) {
                unlink($temporary);
            }
        }
    }
}

/** @param resource $stream */
function readIdxBytes($stream, int $length): string {
    $bytes = '';
    while (strlen($bytes) < $length) {
        $chunk = gzread($stream, $length - strlen($bytes));
        if ($chunk === false || $chunk === '') {
            throw new RuntimeException('Arquivo IDX incompleto.');
        }
        $bytes .= $chunk;
    }
    return $bytes;
}

/** @return Generator<int, array{0: array, 1: int}> */
function readFashionSplit(string $directory, string $split, int $limit): Generator {
    $images = @gzopen("$directory/$split-images-idx3-ubyte.gz", 'rb');
    $labels = @gzopen("$directory/$split-labels-idx1-ubyte.gz", 'rb');
    try {
        if ($images === false || $labels === false) {
            throw new RuntimeException("Não foi possível ler os arquivos IDX de $split.");
        }
        $imageHeader = unpack('Nmagic/Ncount/Nrows/Ncolumns', readIdxBytes($images, 16));
        $labelHeader = unpack('Nmagic/Ncount', readIdxBytes($labels, 8));
        if ($imageHeader['magic'] !== 2051 || $labelHeader['magic'] !== 2049
            || $imageHeader['rows'] !== IMAGE_SIDE || $imageHeader['columns'] !== IMAGE_SIDE
            || $imageHeader['count'] !== $labelHeader['count'] || $limit > $imageHeader['count']) {
            throw new RuntimeException("Cabeçalhos IDX inválidos ou limite acima da quantidade de imagens em $split.");
        }

        for ($index = 0; $index < $limit; $index++) {
            $pixels = unpack('C*', readIdxBytes($images, IMAGE_PIXELS));
            $label = ord(readIdxBytes($labels, 1));
            if (!isset(FASHION_CLASSES[$label])) {
                throw new RuntimeException("Classe $label inválida em $split.");
            }
            $normalized = array_map(fn(int $pixel) => $pixel / 255.0, array_values($pixels));
            yield [array_chunk($normalized, IMAGE_SIDE), $label];
        }
    } finally {
        if ($images !== false) {
            gzclose($images);
        }
        if ($labels !== false) {
            gzclose($labels);
        }
    }
}

function fashionImagePreview(array $image, int $expected, array $probabilities): array {
    $predicted = Metrics::argmax($probabilities);
    $pixels = array_map(fn($value) => (int) round($value * 255), array_merge(...$image));
    return [
        'size' => IMAGE_SIDE,
        'pixels' => base64_encode(pack('C*', ...$pixels)),
        'expected' => FASHION_CLASSES[$expected],
        'predicted' => FASHION_CLASSES[$predicted],
        'correct' => $expected === $predicted,
    ];
}

function trainFashionModel(NeuralNetwork $model, array $inputs, array $targets, int $epochs, ?int $previewEvery, ?array $validation): void {
    if ($previewEvery === null) {
        $model->train($inputs, $targets, $epochs, verbose: true, validationData: $validation);
        return;
    }

    $sample = array_slice($inputs, 0, 8);
    $labels = array_map(Metrics::argmax(...), array_slice($targets, 0, count($sample)));
    for ($completed = 0; $completed < $epochs; $completed += $chunk) {
        $chunk = min($previewEvery, $epochs - $completed);
        $model->train($inputs, $targets, $chunk, verbose: true, validationData: $validation);
        $images = [];
        foreach ($model->predict($sample) as $index => $prediction) {
            $images[] = fashionImagePreview($sample[$index], $labels[$index], $prediction);
        }
        echo '@fashion-progress ' . json_encode([
            'epoch' => $completed + $chunk, 'total' => $epochs, 'images' => $images,
        ], JSON_THROW_ON_ERROR | JSON_UNESCAPED_UNICODE) . PHP_EOL;
    }
}

function reportTestResults(NeuralNetwork $model, string $directory, int $testLimit, bool $preview = false): void {
    $correctByClass = $totalByClass = array_fill(0, count(FASHION_CLASSES), 0);
    $examples = [];
    $inputs = $targets = [];
    foreach (readFashionSplit($directory, 't10k', $testLimit) as $index => [$image, $label]) {
        $inputs[] = $image;
        $targets[] = $label;
        if (count($inputs) < BATCH_SIZE && $index + 1 < $testLimit) {
            continue;
        }

        foreach ($model->predict($inputs) as $row => $probabilities) {
            $expected = $targets[$row];
            $predicted = Metrics::argmax($probabilities);
            $totalByClass[$expected]++;
            if ($expected === $predicted) {
                $correctByClass[$expected]++;
            }
            if (count($examples) < 8) {
                $examples[] = [$expected, $predicted, $probabilities[$predicted]];
                if ($preview) {
                    echo '@image ' . json_encode(fashionImagePreview($inputs[$row], $expected, $probabilities),
                        JSON_THROW_ON_ERROR | JSON_UNESCAPED_UNICODE) . PHP_EOL;
                }
            }
        }
        $inputs = $targets = [];
    }

    $correct = array_sum($correctByClass);
    printf("\nAcurácia no teste oficial: %.2f%% (%d/%d)\n", 100 * $correct / $testLimit, $correct, $testLimit);
    echo "Acertos por classe:\n";
    foreach (FASHION_CLASSES as $class => $name) {
        printf("  %s: %d/%d\n", $name, $correctByClass[$class], $totalByClass[$class]);
    }

    echo "\nPrimeiras previsões do teste:\n";
    foreach ($examples as [$expected, $predicted, $probability]) {
        printf("  Real: %s | Previsto: %s (%.1f%%)\n",
            FASHION_CLASSES[$expected], FASHION_CLASSES[$predicted], 100 * $probability);
    }
}

function runFashionMnist(): void {
    $options = getopt('', ['data-dir:', 'train-limit:', 'test-limit:', 'epochs:', 'hidden:', 'activation:', 'optimizer:', 'plateau', 'validation-limit:', 'preview', 'preview-every:', 'help'], $argumentIndex);
    if (isset($options['help'])) {
        echo "Uso: php examples/11_fashion_mnist.php [--data-dir=DIR] [--train-limit=1200]\n"
            . "      [--test-limit=400] [--epochs=5] [--hidden=24] [--activation=relu|silu|prelu|mish|softsign] [--optimizer=adam|nadam|radam] [--plateau] [--validation-limit=200] [--preview]\n";
        return;
    }
    if ($argumentIndex !== $_SERVER['argc'] || array_filter($options, 'is_array') !== []) {
        throw new InvalidArgumentException('Argumentos inválidos. Use --help.');
    }
    $trainLimit = readIntegerOption($options, 'train-limit', 1200, 60000);
    $testLimit = readIntegerOption($options, 'test-limit', 400, 10000);
    $epochs = readIntegerOption($options, 'epochs', 5, PHP_INT_MAX);
    $hidden = readIntegerOption($options, 'hidden', 24, PHP_INT_MAX);
    $activation = strtolower($options['activation'] ?? 'relu');
    if (!in_array($activation, ['relu', 'silu', 'prelu', 'mish', 'softsign'], true)) {
        throw new InvalidArgumentException('Ativação inválida. Consulte --help.');
    }
    $optimizer = $options['optimizer'] ?? 'adam';
    if (!in_array($optimizer, ['adam', 'nadam', 'radam'], true)) {
        throw new InvalidArgumentException('Otimizador inválido. Consulte --help.');
    }
    $plateau = isset($options['plateau']);
    $validationLimit = isset($options['validation-limit'])
        ? readIntegerOption($options, 'validation-limit', 200, 59999) : ($plateau ? 200 : 0);
    if ($trainLimit + $validationLimit > 60000) {
        throw new InvalidArgumentException('Treino e validação juntos podem usar até 60.000 imagens.');
    }
    $previewEvery = isset($options['preview']) || isset($options['preview-every'])
        ? readIntegerOption($options, 'preview-every', 1, PHP_INT_MAX) : null;
    $directory = $options['data-dir'] ?? __DIR__ . '/data/fashion-mnist';
    if (!extension_loaded('zlib')) {
        throw new RuntimeException('O exemplo precisa da extensão zlib para ler os arquivos .gz.');
    }
    prepareDataset($directory);

    $inputs = $targets = [];
    foreach (readFashionSplit($directory, 'train', $trainLimit + $validationLimit) as [$image, $label]) {
        $inputs[] = $image;
        $target = array_fill(0, count(FASHION_CLASSES), 0);
        $target[$label] = 1;
        $targets[] = $target;
    }

    $validation = $validationLimit > 0 ? [
        'inputs' => array_splice($inputs, $trainLimit),
        'targets' => array_splice($targets, $trainLimit),
    ] : null;

    $random = new Randomizer(new Mt19937(42));
    $model = new NeuralNetwork([
        new Flatten(),
        new Dense(IMAGE_PIXELS, $hidden, $activation, init: 'he', random: $random),
        new Dense($hidden, count(FASHION_CLASSES), 'softmax', random: $random),
    ]);
    $model->configure([
        'optimizer' => $optimizer,
        'scheduler' => $plateau ? new ReduceLROnPlateau(patience: 1) : null, 'learning_rate' => 0.003, 'loss' => 'crossentropy',
        'batch_size' => BATCH_SIZE, 'seed' => 42,
    ]);

    printf("Fashion MNIST | Treino: %d imagens | Teste: %d imagens | Dense: %d neurônios (%s) | %s\n",
        $trainLimit, $testLimit, $hidden, $activation, $optimizer);
    if ($validationLimit > 0) {
        printf("Validação: %d imagens | Taxa %s\n", $validationLimit, $plateau ? 'adaptativa' : 'fixa');
    }
    $started = hrtime(true);
    trainFashionModel($model, $inputs, $targets, $epochs, $previewEvery, $validation);
    printf("Tempo de treino: %.2f s\n", (hrtime(true) - $started) / 1e9);

    reportTestResults($model, $directory, $testLimit, $previewEvery !== null);
}

try {
    runFashionMnist();
} catch (Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
