<?php
declare(strict_types=1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Layer\Dense;
use NeuralNetwork\Layer\Flatten;
use NeuralNetwork\Layer\LayerInterface;
use NeuralNetwork\Optimizer\OptimizerInterface;
use Random\Engine\Mt19937;
use Random\Randomizer;

final class ExampleEmbedding implements LayerInterface {
    private array $weights = [];
    private array $tokenIds = [];
    private array $weightGradients = [];

    public function __construct(
        int $vocabularySize,
        private readonly int $dimensions,
        Randomizer $random
    ) {
        for ($id = 0; $id < $vocabularySize; $id++) {
            for ($column = 0; $column < $dimensions; $column++) {
                $this->weights[$id][$column] = $random->getInt(-1000, 1000) / 10000;
            }
        }
    }

    public function forward(array $input, bool $training = false): array {
        if ($training) {
            $this->tokenIds = $input;
        }

        return array_map(fn(array $ids) => array_map(function (int $id): array {
            return $this->weights[$id] ?? throw new InvalidArgumentException("Token desconhecido: $id.");
        }, $ids), $input);
    }

    public function backward(array $outputGradient): array {
        $this->weightGradients = array_fill(0, count($this->weights), array_fill(0, $this->dimensions, 0.0));
        $inputGradient = [];
        foreach ($this->tokenIds as $sample => $ids) {
            foreach ($ids as $position => $id) {
                foreach ($outputGradient[$sample][$position] as $column => $gradient) {
                    // All occurrences of the same ID share the same row.
                    $this->weightGradients[$id][$column] += $gradient;
                }
                // Discrete IDs have no derivative.
                $inputGradient[$sample][$position] = 0.0;
            }
        }
        return $inputGradient;
    }

    public function updateParams(OptimizerInterface $optimizer, int $layerIndex): void {
        // The optimizer interface expects a bias vector. Embedding lookup uses no bias.
        $unusedBias = [0.0];
        $optimizer->update($layerIndex, $this->weights, $unusedBias, $this->weightGradients, [0.0]);
    }

    public function getParams(): array {
        return ['weights' => $this->weights];
    }

    public function setParams(array $params): void {
        $this->weights = $params['weights'];
    }

    public function getOutputShape(array $inputShape): array {
        if (count($inputShape) !== 2) {
            throw new InvalidArgumentException('Esperado um lote de sequências de IDs.');
        }
        return [...$inputShape, $this->dimensions];
    }
}

/** Divide o texto em palavras e sinais de pontuação. */
function tokenize(string $text): array {
    $count = preg_match_all('/\p{L}[\p{L}\p{M}]*|\p{N}+|[^\p{L}\p{M}\p{N}\s]/u', $text, $matches);
    if ($count === false) {
        throw new InvalidArgumentException('O texto deve estar em UTF-8.');
    }
    return $matches[0];
}

function runExample(array $arguments): void {
    $sentences = [
        'o gato dormiu no sofá.',
        'o cachorro dormiu no tapete.',
        'o gato correu pelo jardim.',
        'o cachorro correu pelo quintal.',
        'o aluno calculou o volume do paralelepípedo.',
        'a aluna calculou a área do quadrado.'
    ];
    $window = 3;
    $dimensions = 6;
    $contexts = array_map(tokenize(...), $sentences);
    $vocabulary = array_values(array_unique(array_merge(...$contexts)));
    $tokenIds = array_flip($vocabulary);

    $options = getopt('', ['optimizer:'], $argumentIndex);
    $optimizer = $options['optimizer'] ?? 'adam';
    if (!in_array($optimizer, ['adam', 'adagrad'], true)) {
        throw new InvalidArgumentException('Use --optimizer=adam ou --optimizer=adagrad antes do contexto.');
    }
    $prompt = $arguments[$argumentIndex] ?? 'o gato dormiu';
    $promptTokens = array_slice(tokenize($prompt), -$window);
    if (count($arguments) > $argumentIndex + 1 || count($promptTokens) !== $window) {
        throw new InvalidArgumentException('Passe um contexto entre aspas com pelo menos três tokens.');
    }
    $context = [];
    foreach ($promptTokens as $token) {
        $context[] = $tokenIds[$token] ?? throw new InvalidArgumentException("Fora do vocabulário: $token.");
    }

    $inputs = $targets = [];
    foreach ($contexts as $tokens) {
        $ids = array_map(fn(string $token) => $tokenIds[$token], $tokens);
        for ($position = $window; $position < count($ids); $position++) {
            $inputs[] = array_slice($ids, $position - $window, $window);
            $target = array_fill(0, count($vocabulary), 0.0);
            $target[$ids[$position]] = 1.0;
            $targets[] = $target;
        }
    }

    $random = new Randomizer(new Mt19937(42));
    $embedding = new ExampleEmbedding(count($vocabulary), $dimensions, $random);
    $model = new NeuralNetwork([
        $embedding,
        new Flatten(),
        new Dense($window * $dimensions, 24, 'tanh', random: $random),
        new Dense(24, count($vocabulary), 'softmax', random: $random),
    ]);
    $model->configure([
        'optimizer' => $optimizer,
        'learning_rate' => 0.015,
        'loss' => 'crossentropy',
        'batch_size' => 8,
        'seed' => 42,
    ]);

    $before = $embedding->getParams()['weights'][$context[0]];
    $history = $model->train($inputs, $targets, 160);
    $after = $embedding->getParams()['weights'][$context[0]];
    $probabilities = $model->predict($context);
    arsort($probabilities);

    printf("Vocabulário: %d tokens | Treino: %d pares de contexto e próximo token | Otimizador: %s\n", count($vocabulary), count($inputs), $optimizer);
    printf("Contexto: %s → IDs %s\n", implode(' ', $promptTokens), implode(', ', $context));
    $formatVector = fn(array $vector) => implode(', ', array_map(fn(float $value) => sprintf('%+.3f', $value), $vector));
    printf("Vetor de «%s» antes:  [%s]\n", $promptTokens[0], $formatVector($before));
    printf("Vetor de «%s» depois: [%s]\n", $promptTokens[0], $formatVector($after));
    printf("Perda inicial: %.4f | final: %.4f\n", $history[0]['loss'], $history[array_key_last($history)]['loss']);
    echo "Próximos tokens mais prováveis:\n";
    foreach (array_slice($probabilities, 0, 3, true) as $id => $probability) {
        printf("  %-18s %6.2f%%\n", $vocabulary[$id], 100 * $probability);
    }

    $generated = $promptTokens;
    for ($step = 0; $step < 12; $step++) {
        $distribution = $model->predict($context);
        $nextId = array_keys($distribution, max($distribution), true)[0];
        $nextToken = $vocabulary[$nextId];
        $generated[] = $nextToken;
        if (in_array($nextToken, ['.', '!', '?'], true)) {
            break;
        }
        $context = [...array_slice($context, 1), $nextId];
    }
    echo "Continuação: " . preg_replace('/ (\p{P})/u', '$1', implode(' ', $generated)) . PHP_EOL;
}

try {
    runExample($argv);
} catch (Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
