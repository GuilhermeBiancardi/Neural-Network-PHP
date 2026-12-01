<?php
declare(strict_types=1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Helper\Metrics;
use NeuralNetwork\Layer\Dense;
use Random\Engine\Mt19937;
use Random\Randomizer;

final class GridWorld {
    public const MAP = [
        'S..#......',
        '.#.#.###..',
        '.#...#....',
        '.###.#.#..',
        '.....#.#..',
        '..##...#..',
        '....#.....',
        '.##.#.##..',
        '....#.....',
        '..#......G',
    ];
    public const WIDTH = 10;
    public const START = 0;
    public const MAX_STEPS = 80;
    public const DEFAULT_EPISODES = 400;
    public const MAX_EPISODES = 800;
    public const ACTIONS = [[-1, 0], [0, 1], [1, 0], [0, -1]];

    public function move(int $state, int $action): array {
        [$dy, $dx] = self::ACTIONS[$action];
        $row = intdiv($state, self::WIDTH) + $dy;
        $column = $state % self::WIDTH + $dx;
        if ($row < 0 || $row >= count(self::MAP) || $column < 0 || $column >= self::WIDTH
            || self::MAP[$row][$column] === '#') {
            return [$state, -0.2, false];
        }
        $next = $row * self::WIDTH + $column;
        $finished = self::MAP[$row][$column] === 'G';
        return [$next, $finished ? 1.0 : -0.04, $finished];
    }

    public function startingStates(): array {
        $states = [];
        foreach (self::MAP as $row => $line) {
            foreach (str_split($line) as $column => $cell) {
                if ($cell !== '#' && $cell !== 'G') {
                    $states[] = $row * self::WIDTH + $column;
                }
            }
        }
        return $states;
    }
}

function encodeGridState(int $state): array {
    $input = array_fill(0, GridWorld::WIDTH * count(GridWorld::MAP), 0.0);
    $input[$state] = 1.0;
    return $input;
}

/** DQN mínimo com experiências reutilizadas e uma rede-alvo periódica. */
final class GridAgent {
    private const REPLAY_CAPACITY = 1024;
    private const BATCH_SIZE = 24;
    private const DISCOUNT = 0.97;
    private const TARGET_SYNC_INTERVAL = 25;

    private array $replay = [];
    private int $nextSlot = 0;
    private int $updates = 0;
    private array $layers;
    private array $targetLayers;
    private NeuralNetwork $online;
    private NeuralNetwork $target;

    public function __construct(private readonly Randomizer $random, int $seed) {
        $inputSize = GridWorld::WIDTH * count(GridWorld::MAP);
        $actions = count(GridWorld::ACTIONS);
        $this->layers = [
            new Dense($inputSize, 24, 'tanh', random: $random),
            new Dense(24, $actions, 'linear', random: $random),
        ];
        $this->targetLayers = array_map(fn(Dense $layer) => clone $layer, $this->layers);
        $this->online = new NeuralNetwork($this->layers);
        $this->online->configure([
            'optimizer' => 'adam', 'learning_rate' => 0.004, 'loss' => 'mse',
            'batch_size' => self::BATCH_SIZE, 'seed' => $seed,
        ]);
        $this->target = new NeuralNetwork($this->targetLayers);
    }

    public function act(int $state, float $epsilon = 0.0): int {
        if ($epsilon > 0 && $this->random->getInt(0, 9999) / 10000 < $epsilon) {
            return $this->random->getInt(0, count(GridWorld::ACTIONS) - 1);
        }
        return Metrics::argmax($this->online->predict(encodeGridState($state)));
    }

    public function remember(int $state, int $action, float $reward, int $next, bool $finished): void {
        $this->replay[$this->nextSlot] = [$state, $action, $reward, $next, $finished];
        $this->nextSlot = ($this->nextSlot + 1) % self::REPLAY_CAPACITY;
    }

    public function learn(): void {
        if (count($this->replay) < self::BATCH_SIZE) {
            return;
        }
        $batch = array_slice($this->random->shuffleArray($this->replay), 0, self::BATCH_SIZE);
        $inputs = array_map(encodeGridState(...), array_column($batch, 0));
        $nextInputs = array_map(encodeGridState(...), array_column($batch, 3));
        $targets = $this->online->predict($inputs);
        $nextValues = $this->target->predict($nextInputs);
        foreach ($batch as $index => [, $action, $reward, , $finished]) {
            $targets[$index][$action] = $finished ? $reward : $reward + self::DISCOUNT * max($nextValues[$index]);
        }
        $this->online->train($inputs, $targets, 1);

        if (++$this->updates % self::TARGET_SYNC_INTERVAL === 0) {
            foreach ($this->layers as $i => $layer) {
                $this->targetLayers[$i]->setParams($layer->getParams());
            }
        }
    }
}

function evaluateGridEpisode(GridWorld $world, int $start, callable $chooseAction): array {
    $path = [$start];
    $rewardTotal = 0.0;
    $state = $start;
    for ($step = 1; $step <= GridWorld::MAX_STEPS; $step++) {
        [$state, $reward, $finished] = $world->move($state, $chooseAction($state));
        $path[] = $state;
        $rewardTotal += $reward;
        if ($finished) {
            return ['success' => true, 'steps' => $step, 'reward' => $rewardTotal, 'path' => $path];
        }
    }
    return ['success' => false, 'steps' => GridWorld::MAX_STEPS, 'reward' => $rewardTotal, 'path' => $path];
}

function summarizeGridEpisodes(array $episodes): array {
    $successes = array_filter($episodes, fn(array $episode) => $episode['success']);
    return [
        'successes' => count($successes),
        'total' => count($episodes),
        'averageReward' => array_sum(array_column($episodes, 'reward')) / count($episodes),
        'averageSuccessSteps' => $successes === [] ? null : array_sum(array_column($successes, 'steps')) / count($successes),
    ];
}

function printGridPath(array $episode): void {
    $map = GridWorld::MAP;
    foreach (array_slice($episode['path'], 1) as $state) {
        $row = intdiv($state, GridWorld::WIDTH);
        $column = $state % GridWorld::WIDTH;
        if ($map[$row][$column] === '.') {
            $map[$row][$column] = '*';
        }
    }
    echo implode(PHP_EOL, $map) . PHP_EOL;
}

function runGridWorld(): void {
    $options = getopt('', ['episodes:', 'seed:', 'preview-every:', 'json', 'help'], $argumentIndex);
    if (isset($options['help'])) {
        echo "Uso: php examples/12_reinforcement_gridworld.php [--episodes=" . GridWorld::DEFAULT_EPISODES . "] [--seed=42] [--preview-every=10] [--json]\n";
        return;
    }
    if ($argumentIndex !== $_SERVER['argc'] || array_filter($options, 'is_array') !== []) {
        throw new InvalidArgumentException('Argumentos inválidos. Use --help.');
    }
    $episodes = filter_var($options['episodes'] ?? GridWorld::DEFAULT_EPISODES, FILTER_VALIDATE_INT,
        ['options' => ['min_range' => 1, 'max_range' => GridWorld::MAX_EPISODES]]);
    $seed = filter_var($options['seed'] ?? 42, FILTER_VALIDATE_INT, ['options' => ['min_range' => 0, 'max_range' => 2147483647]]);
    $previewEvery = filter_var($options['preview-every'] ?? 10, FILTER_VALIDATE_INT,
        ['options' => ['min_range' => 1, 'max_range' => GridWorld::MAX_EPISODES]]);
    if ($previewEvery === false) {
        throw new InvalidArgumentException('Intervalo de atualização inválido.');
    }
    if ($episodes === false || $seed === false) {
        throw new InvalidArgumentException('Use 1 a ' . GridWorld::MAX_EPISODES . ' episódios e uma semente inteira não negativa de até 2147483647.');
    }

    $random = new Randomizer(new Mt19937($seed));
    $baselineRandom = new Randomizer(new Mt19937($seed ^ 123456789));
    $world = new GridWorld();
    $agent = new GridAgent($random, $seed);
    $history = [];
    $transitions = 0;
    $trainedPolicy = fn(int $state) => $agent->act($state);
    $published = 0;
    $starts = $world->startingStates();
    printf("Labirinto %d×%d | %d episódios | semente %d\n", GridWorld::WIDTH, count(GridWorld::MAP), $episodes, $seed);

    for ($episode = 0; $episode < $episodes; $episode++) {
        // Visitar pontos distintos ajuda a descobrir a saída antes de aprender os caminhos mais longos.
        $state = $episode % 4 === 0 ? GridWorld::START : $starts[$random->getInt(0, count($starts) - 1)];
        $epsilon = max(0.1, 1.0 - 0.9 * $episode / max(1, $episodes * 0.8));
        $totalReward = 0.0;
        for ($step = 1; $step <= GridWorld::MAX_STEPS; $step++) {
            $action = $agent->act($state, $epsilon);
            [$next, $reward, $finished] = $world->move($state, $action);
            $agent->remember($state, $action, $reward, $next, $finished);
            if (++$transitions % 4 === 0) {
                $agent->learn();
            }
            $totalReward += $reward;
            $state = $next;
            if ($finished) {
                break;
            }
        }
        $steps = min($step, GridWorld::MAX_STEPS);
        $history[] = ['reward' => $totalReward, 'steps' => $steps];
        $completed = $episode + 1;
        if ($completed % $previewEvery === 0 || $completed === $episodes) {
            $recent = array_slice($history, -10);
            printf("Episódio %d | recompensa média (últimos %d): %.3f | exploração: %.0f%%\n",
                $completed, count($recent), array_sum(array_column($recent, 'reward')) / count($recent), $epsilon * 100);
            if (isset($options['json'])) {
                echo '@grid-progress ' . json_encode([
                    'episode' => $completed, 'total' => $episodes, 'map' => GridWorld::MAP,
                    'path' => evaluateGridEpisode($world, GridWorld::START, $trainedPolicy),
                    'history' => array_slice($history, $published),
                ], JSON_THROW_ON_ERROR) . PHP_EOL;
                $published = $completed;
            }
        }
    }

    $randomPolicy = fn() => $baselineRandom->getInt(0, count(GridWorld::ACTIONS) - 1);
    $trained = $baseline = [];
    foreach ($starts as $start) {
        $trained[] = evaluateGridEpisode($world, $start, $trainedPolicy);
        $baseline[] = evaluateGridEpisode($world, $start, $randomPolicy);
    }
    $trainedSummary = summarizeGridEpisodes($trained);
    $baselineSummary = summarizeGridEpisodes($baseline);
    $path = $trained[0];
    foreach (['Agente treinado' => $trainedSummary, 'Agente aleatório' => $baselineSummary] as $label => $summary) {
        printf("%s: %d/%d chegadas | recompensa média: %.3f\n",
            $label, $summary['successes'], $summary['total'], $summary['averageReward']);
    }
    printf("Percurso a partir de S: %s em %d passos | recompensa %.3f\n",
        $path['success'] ? 'chegou à saída' : 'limite atingido', $path['steps'], $path['reward']);
    printGridPath($path);

    if (isset($options['json'])) {
        echo '@grid ' . json_encode([
            'map' => GridWorld::MAP, 'path' => $path, 'history' => $history,
            'trained' => $trainedSummary, 'baseline' => $baselineSummary,
        ], JSON_THROW_ON_ERROR) . PHP_EOL;
    }
}

try {
    runGridWorld();
} catch (Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
