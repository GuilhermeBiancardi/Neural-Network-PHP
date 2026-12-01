<?php
declare(strict_types=1);

// Preserve direct inclusion and load any installed optional backends.
if (is_file(__DIR__ . '/vendor/autoload.php')) {
    require_once __DIR__ . '/vendor/autoload.php';
}
if (!class_exists(\NeuralNetwork\Helper\TensorShape::class)) {
    spl_autoload_register(static function (string $class): void {
        $prefix = 'NeuralNetwork\\';
        if (str_starts_with($class, $prefix)) {
            $file = __DIR__ . '/src/' . str_replace('\\', '/', substr($class, strlen($prefix))) . '.php';
            if (is_file($file)) {
                require_once $file;
            }
        }
    });
}

use NeuralNetwork\Data\DataLoader;
use NeuralNetwork\Helper\TensorShape;
use NeuralNetwork\Layer\Dense;
use NeuralNetwork\Layer\Dropout;
use NeuralNetwork\Layer\LayerInterface;
use NeuralNetwork\Loss\CrossEntropy;
use NeuralNetwork\Loss\LossFunctionInterface;
use NeuralNetwork\Loss\MSE;
use NeuralNetwork\Optimizer\Adagrad;
use NeuralNetwork\Optimizer\Adam;
use NeuralNetwork\Optimizer\AdamW;
use NeuralNetwork\Optimizer\CheckedOptimizer;
use NeuralNetwork\Optimizer\CheckpointableOptimizer;
use NeuralNetwork\Optimizer\Nadam;
use NeuralNetwork\Optimizer\Nesterov;
use NeuralNetwork\Optimizer\RAdam;
use NeuralNetwork\Optimizer\RMSProp;
use NeuralNetwork\Optimizer\SGD;
use NeuralNetwork\Persistence\Checkpoint;
use NeuralNetwork\Scheduler\ReduceLROnPlateau;
use Random\Engine\Mt19937;
use Random\Randomizer;

class NeuralNetwork {
    /** @var list<LayerInterface> */
    private array $layers;
    private CheckpointableOptimizer $optimizer;
    private LossFunctionInterface $lossFunction;
    private int $batchSize = 32;
    private ?int $seed = null;
    private int $completedEpochs = 0;
    private ?ReduceLROnPlateau $scheduler = null;

    /** @param list<LayerInterface> $layers */
    public function __construct(array $layers, float $learningRate = 0.01) {
        if ($layers === [] || !array_is_list($layers)) {
            throw new InvalidArgumentException('Provide a non-empty list of layers.');
        }
        foreach ($layers as $layer) {
            if (!$layer instanceof LayerInterface) {
                throw new InvalidArgumentException('Every layer must implement LayerInterface.');
            }
        }
        if (count(array_unique(array_map(spl_object_id(...), $layers))) !== count($layers)) {
            throw new InvalidArgumentException('Use a distinct layer instance at each position.');
        }
        $this->layers = $layers;
        $this->optimizer = new SGD($learningRate);
        $this->lossFunction = new MSE();
    }

    public function configure(array $options): void {
        $allowed = ['optimizer', 'learning_rate', 'momentum', 'weight_decay', 'gradient_clip', 'batch_size', 'loss', 'seed', 'scheduler'];
        if (array_diff(array_keys($options), $allowed) !== []) {
            throw new InvalidArgumentException('Unknown training option.');
        }
        $batchSize = $options['batch_size'] ?? $this->batchSize;
        $seed = array_key_exists('seed', $options) ? $options['seed'] : $this->seed;
        if (!is_int($batchSize) || $batchSize < 1 || ($seed !== null && !is_int($seed))) {
            throw new InvalidArgumentException('Provide a positive integer batch size and an integer or null seed.');
        }
        $loss = $this->lossFunction;
        if (array_key_exists('loss', $options)) {
            $loss = match ($options['loss']) {
                'mse' => new MSE(),
                'crossentropy' => new CrossEntropy(true),
                default => throw new InvalidArgumentException('Unknown loss.'),
            };
            $this->validateOutputLayer($loss);
        }

        $scheduler = $this->scheduler;
        if (array_key_exists('scheduler', $options)) {
            $scheduler = $options['scheduler'];
            if ($scheduler !== null && !$scheduler instanceof ReduceLROnPlateau) {
                throw new InvalidArgumentException('Scheduler must be ReduceLROnPlateau or null.');
            }
            $scheduler = $scheduler === null ? null : clone $scheduler;
        }

        $optimizer = $this->optimizer;
        if (array_intersect(array_keys($options), ['optimizer', 'learning_rate', 'momentum', 'weight_decay', 'gradient_clip']) !== []) {
            $name = $options['optimizer'] ?? match (get_class($optimizer)) {
                Adagrad::class => 'adagrad',
                Adam::class => 'adam',
                AdamW::class => 'adamw',
                Nadam::class => 'nadam',
                RAdam::class => 'radam',
                RMSProp::class => 'rmsprop',
                Nesterov::class => 'nesterov',
                default => 'sgd',
            };
            if (!is_string($name)) {
                throw new InvalidArgumentException('Optimizer name must be a string.');
            }
            $name = strtolower($name);
            $supported = match ($name) {
                'sgd', 'nesterov' => ['momentum', 'weight_decay', 'gradient_clip'],
                'adam', 'nadam', 'radam' => ['gradient_clip'],
                'adamw' => ['weight_decay', 'gradient_clip'],
                'rmsprop', 'adagrad' => [],
                default => throw new InvalidArgumentException("Unknown optimizer: $name."),
            };
            foreach (['momentum', 'weight_decay', 'gradient_clip', 'learning_rate'] as $key) {
                if (!array_key_exists($key, $options)) {
                    continue;
                }
                if ($key !== 'learning_rate' && !in_array($key, $supported, true)) {
                    throw new InvalidArgumentException("$key is not supported by $name.");
                }
                if (!is_int($options[$key]) && !is_float($options[$key])) {
                    throw new InvalidArgumentException("$key must be numeric.");
                }
            }

            $config = array_key_exists('optimizer', $options) ? [] : $optimizer->getConfig();
            $rate = $options['learning_rate'] ?? $config[0] ?? (in_array($name, ['sgd', 'nesterov', 'adagrad'], true) ? 0.01 : ($name === 'nadam' ? 0.002 : 0.001));
            $optimizer = match ($name) {
                'sgd' => new SGD($rate, $options['momentum'] ?? $config[1] ?? 0.0,
                    $options['weight_decay'] ?? $config[2] ?? 0.0, $options['gradient_clip'] ?? $config[3] ?? 0.0),
                'nesterov' => new Nesterov($rate, $options['momentum'] ?? $config[1] ?? 0.9,
                    $options['weight_decay'] ?? $config[2] ?? 0.0, $options['gradient_clip'] ?? $config[3] ?? 0.0),
                'adam' => new Adam($rate, clipValue: $options['gradient_clip'] ?? $config[4] ?? 0.0),
                'nadam' => new Nadam($rate, $config[1] ?? 0.9, $config[2] ?? 0.999,
                    $config[3] ?? 1e-8, $options['gradient_clip'] ?? $config[4] ?? 0.0, $config[5] ?? 0.004),
                'radam' => new RAdam($rate, $config[1] ?? 0.9, $config[2] ?? 0.999,
                    $config[3] ?? 1e-8, $options['gradient_clip'] ?? $config[4] ?? 0.0),
                'adamw' => new AdamW($rate, weightDecay: $options['weight_decay'] ?? $config[4] ?? 0.01,
                    clipValue: $options['gradient_clip'] ?? $config[5] ?? 0.0),
                'rmsprop' => new RMSProp($rate),
                'adagrad' => new Adagrad($rate, $config[1] ?? 1e-10),
            };
        }

        $this->optimizer = $optimizer;
        $this->scheduler = $scheduler;
        $this->lossFunction = $loss;
        $this->batchSize = $batchSize;
        $this->seed = $seed;
    }

    public function getLearningRate(): float {
        return $this->optimizer->getConfig()[0];
    }

    public function predict(array $input): array {
        $shape = TensorShape::of($input, 'Input');
        $single = count($shape) === 1;
        if ($single) {
            $input = [$input];
            array_unshift($shape, 1);
        }
        $this->outputShape($shape);
        $result = $this->forward($input, false);
        TensorShape::of($result, 'Prediction');
        return $single ? $result[0] : $result;
    }

    /**
     * @param array{inputs: array, targets: array}|null $validationData
     * @return list<array{epoch: int, loss: float, validation_loss: ?float, learning_rate?: float, next_learning_rate?: float}>
     */
    public function train(
        array $inputs,
        array $targets,
        int $epochs,
        int $patience = 0,
        bool $verbose = false,
        ?array $validationData = null
    ): array {
        if ($epochs < 1 || $patience < 0) {
            throw new InvalidArgumentException('Epochs must be positive and patience must be non-negative.');
        }
        if ($this->scheduler !== null && $validationData === null) {
            throw new InvalidArgumentException('A plateau scheduler requires validation data.');
        }
        $this->validateDataset($inputs, $targets);
        if ($validationData !== null) {
            if (!is_array($validationData['inputs'] ?? null) || !is_array($validationData['targets'] ?? null)) {
                throw new InvalidArgumentException('Validation data requires inputs and targets.');
            }
            $this->validateDataset($validationData['inputs'], $validationData['targets']);
        }

        $loader = new DataLoader($inputs, $targets, $this->batchSize, false);
        $history = [];
        $best = $bestScheduler = null;
        $bestLoss = INF;
        $stale = 0;
        $useLogits = $this->lossFunction instanceof CrossEntropy;
        $last = count($this->layers) - 1;

        for ($epoch = 0; $epoch < $epochs; $epoch++) {
            $random = $this->seed === null ? null : new Randomizer(new Mt19937(
                (int) hexdec(substr(hash('sha256', "$this->seed:$this->completedEpochs"), 0, 8))
            ));
            $weightedLoss = 0.0;
            foreach ($loader->getIterator($random, true) as [$batchInputs, $batchTargets]) {
                $snapshot = $this->snapshot();
                try {
                    $output = $this->forward($batchInputs, true, $useLogits, $random);
                    $loss = $this->calculateLoss($output, $batchTargets);
                    $nextLoss = $weightedLoss + $loss * (count($batchInputs) / count($inputs));
                    if (!is_finite($nextLoss)) {
                        throw new RuntimeException('Non-finite epoch loss.');
                    }
                    $gradient = $this->lossFunction->calculateGradient($output, $batchTargets);
                    TensorShape::of($gradient, 'Loss gradient');
                    for ($i = $last; $i >= 0; $i--) {
                        $layer = $this->layers[$i];
                        $gradient = $useLogits && $i === $last && $layer instanceof Dense
                            ? $layer->backwardLogits($gradient)
                            : $layer->backward($gradient);
                        TensorShape::of($gradient, "Layer $i gradient");
                    }
                    $optimizer = new CheckedOptimizer($this->optimizer);
                    foreach ($this->layers as $i => $layer) {
                        $layer->updateParams($optimizer, $i);
                    }
                    $weightedLoss = $nextLoss;
                } catch (Throwable $exception) {
                    $this->restore($snapshot);
                    throw $exception;
                }
            }

            $validationLoss = $validationData === null ? null : $this->evaluate(
                $validationData['inputs'], $validationData['targets'], $useLogits
            );
            $entry = ['epoch' => ++$this->completedEpochs, 'loss' => $weightedLoss, 'validation_loss' => $validationLoss];
            if ($this->scheduler !== null && $validationLoss !== null) {
                $rate = $this->getLearningRate();
                $nextRate = $this->scheduler->step($validationLoss, $rate);
                if ($nextRate < $rate) {
                    $config = $this->optimizer->getConfig();
                    $config[0] = $nextRate;
                    $optimizerClass = get_class($this->optimizer);
                    $adjusted = new $optimizerClass(...$config);
                    $adjusted->setState($this->optimizer->getState());
                    $this->optimizer = $adjusted;
                }
                $entry['learning_rate'] = $rate;
                $entry['next_learning_rate'] = $nextRate;
            }
            $history[] = $entry;
            if ($verbose) {
                $message = "Epoch $this->completedEpochs: Loss = $weightedLoss";
                if ($validationLoss !== null) {
                    $message .= ", Validation loss = $validationLoss";
                }
                if (isset($entry['learning_rate'])) {
                    $message .= ", Learning rate = $rate, Next learning rate = $nextRate";
                }
                echo $message . PHP_EOL;
            }
            if ($patience > 0) {
                $monitoredLoss = $validationLoss ?? $weightedLoss;
                if ($monitoredLoss < $bestLoss) {
                    $bestLoss = $monitoredLoss;
                    $best = $this->snapshot();
                    $bestScheduler = $this->scheduler === null ? null : clone $this->scheduler;
                    $stale = 0;
                } elseif (++$stale >= $patience) {
                    break;
                }
            }
        }
        if ($best !== null) {
            $this->restore($best);
            $this->scheduler = $bestScheduler;
        }
        return $history;
    }

    private function outputShape(array $shape): array {
        foreach ($this->layers as $layer) {
            $shape = $layer->getOutputShape($shape);
        }
        return $shape;
    }

    private function validateOutputLayer(LossFunctionInterface $loss): void {
        $last = $this->layers[array_key_last($this->layers)];
        if ($loss instanceof CrossEntropy && (!$last instanceof Dense || !$last->supportsClassification())) {
            throw new InvalidArgumentException('Cross-entropy requires a final Dense layer with linear or softmax activation.');
        }
    }

    private function validateDataset(array $inputs, array $targets): void {
        $inputShape = TensorShape::of($inputs, 'Inputs');
        $targetShape = TensorShape::of($targets, 'Targets');
        if (count($inputShape) < 2 || count($targetShape) !== 2 || $this->outputShape($inputShape) !== $targetShape) {
            throw new InvalidArgumentException('Inputs and targets must be batches and target shape must match the model output.');
        }
        if ($this->lossFunction instanceof CrossEntropy) {
            $this->lossFunction->validateTargets($targets);
        }
    }

    private function forward(array $input, bool $training, bool $useLogits = false, ?Randomizer $random = null): array {
        $last = array_key_last($this->layers);
        foreach ($this->layers as $i => $layer) {
            TensorShape::of($input, "Layer $i input");
            $input = match (true) {
                $useLogits && $i === $last && $layer instanceof Dense => $layer->forwardLogits($input),
                $random !== null && $layer instanceof Dropout => $layer->forwardWithRandom($input, $training, $random),
                default => $layer->forward($input, $training),
            };
        }
        return $input;
    }

    private function calculateLoss(array $output, array $targets): float {
        TensorShape::of($output, 'Output');
        $loss = $this->lossFunction->calculate($output, $targets);
        if (!is_finite($loss)) {
            throw new RuntimeException('Non-finite loss.');
        }
        return $loss;
    }

    private function evaluate(array $inputs, array $targets, bool $useLogits): float {
        $loss = 0.0;
        $loader = new DataLoader($inputs, $targets, $this->batchSize, false);
        foreach ($loader->getIterator() as [$batchInputs, $batchTargets]) {
            $loss += $this->calculateLoss($this->forward($batchInputs, false, $useLogits), $batchTargets)
                * (count($batchInputs) / count($inputs));
        }
        if (!is_finite($loss)) {
            throw new RuntimeException('Non-finite validation loss.');
        }
        return $loss;
    }

    private function snapshot(): array {
        return [
            array_map(fn(LayerInterface $layer) => $layer->getParams(), $this->layers),
            clone $this->optimizer,
            $this->completedEpochs,
        ];
    }

    private function restore(array $snapshot): void {
        [$parameters, $this->optimizer, $this->completedEpochs] = $snapshot;
        foreach ($this->layers as $i => $layer) {
            $layer->setParams($parameters[$i]);
        }
    }

    public function save(string $filepath): void {
        Checkpoint::save($filepath, $this->layers, $this->optimizer, $this->lossFunction, $this->batchSize,
            $this->seed, $this->completedEpochs, $this->scheduler);
    }

    public static function load(string $filepath): NeuralNetwork {
        [$layers, $optimizer, $loss, $batchSize, $seed, $epoch, $scheduler] = Checkpoint::load($filepath);
        $network = new self($layers);
        $network->validateOutputLayer($loss);
        $network->optimizer = $optimizer;
        $network->lossFunction = $loss;
        $network->batchSize = $batchSize;
        $network->seed = $seed;
        $network->completedEpochs = $epoch;
        $network->scheduler = $scheduler;

        return $network;
    }
}
