<?php
declare(strict_types=1);

namespace NeuralNetwork\Persistence;

use InvalidArgumentException;
use NeuralNetwork\Activation\{ELU, Gelu, HardSigmoid, HardSwish, HardTanh, LeakyRelu, Linear, Mish, PReLU, Relu, Sigmoid, SiLU, Softmax, Softplus, Softsign, Tanh};
use NeuralNetwork\Helper\TensorShape;
use NeuralNetwork\Layer\{BatchNormalization, Conv2D, Dense, Dropout, Flatten, LayerInterface};
use NeuralNetwork\Loss\{CrossEntropy, LossFunctionInterface, MSE};
use NeuralNetwork\Optimizer\{Adagrad, Adam, AdamW, CheckpointableOptimizer, Nadam, Nesterov, RAdam, RMSProp, SGD};
use NeuralNetwork\Scheduler\ReduceLROnPlateau;
use Random\Engine\Mt19937;
use Random\Randomizer;
use RuntimeException;

final class Checkpoint {
    private const MAX_BYTES = 128 * 1024 * 1024;

    private const LAYERS = [
        'dense' => Dense::class,
        'conv2d' => Conv2D::class,
        'batch_normalization' => BatchNormalization::class,
        'dropout' => Dropout::class,
        'flatten' => Flatten::class,
    ];

    private const ACTIVATIONS = [
        'elu' => ELU::class, 'gelu' => Gelu::class, 'hardsigmoid' => HardSigmoid::class,
        'hardswish' => HardSwish::class, 'hardtanh' => HardTanh::class, 'leaky-relu' => LeakyRelu::class,
        'linear' => Linear::class, 'relu' => Relu::class, 'sigmoid' => Sigmoid::class,
        'prelu' => PReLU::class, 'softplus' => Softplus::class,
        'mish' => Mish::class, 'softsign' => Softsign::class,
        'silu' => SiLU::class, 'softmax' => Softmax::class, 'tanh' => Tanh::class,
    ];

    private const OPTIMIZERS = [
        'sgd' => SGD::class, 'adam' => Adam::class, 'adamw' => AdamW::class, 'rmsprop' => RMSProp::class,
        'nesterov' => Nesterov::class, 'adagrad' => Adagrad::class,
        'nadam' => Nadam::class, 'radam' => RAdam::class,
    ];

    public static function save(
        string $path, array $layers, CheckpointableOptimizer $optimizer, LossFunctionInterface $loss,
        int $batchSize, ?int $seed, int $epoch, ?ReduceLROnPlateau $scheduler = null
    ): void {
        $encodedLayers = [];
        foreach ($layers as $layer) {
            $type = self::typeOf($layer, self::LAYERS);
            $params = $layer->getParams();
            if ($type === 'dense') {
                $activation = array_search($params['activation'], self::ACTIVATIONS, true);
                if ($activation === false) {
                    throw new InvalidArgumentException('Checkpoint supports only built-in activations.');
                }
                $params['activation'] = $activation;
            }
            $encodedLayers[] = ['type' => $type, 'params' => $params];
        }
        $model = [
            'format' => 'neural-network-php',
            'version' => 1,
            'layers' => $encodedLayers,
            'optimizer' => [
                'type' => self::typeOf($optimizer, self::OPTIMIZERS),
                'config' => $optimizer->getConfig(),
                'state' => $optimizer->getState(),
            ],
            'loss' => $loss instanceof CrossEntropy ? 'crossentropy' : 'mse',
            'batch_size' => $batchSize,
            'seed' => $seed,
            'epoch' => $epoch,
            'scheduler' => $scheduler?->toArray(),
        ];
        $json = json_encode($model, JSON_THROW_ON_ERROR | JSON_PRESERVE_ZERO_FRACTION, 64);
        if (strlen($json) > self::MAX_BYTES) {
            throw new RuntimeException('Checkpoint exceeds the 128 MiB size limit.');
        }

        $directory = realpath(dirname($path));
        $temporary = $directory === false ? false : @tempnam($directory, '.nn-');
        if ($temporary === false) {
            throw new RuntimeException("Cannot create temporary checkpoint for $path.");
        }
        try {
            if (dirname($temporary) !== $directory || @file_put_contents($temporary, $json) !== strlen($json)
                || !@rename($temporary, $path)) {
                throw new RuntimeException("Cannot write checkpoint to $path.");
            }
        } finally {
            if (is_file($temporary)) {
                @unlink($temporary);
            }
        }
    }

    public static function load(string $path): array {
        $json = is_file($path) ? @file_get_contents($path, length: self::MAX_BYTES + 1) : false;
        if ($json === false || strlen($json) > self::MAX_BYTES) {
            throw new RuntimeException('Checkpoint could not be read or exceeds the 128 MiB size limit.');
        }

        try {
            $data = json_decode($json, true, 64, JSON_THROW_ON_ERROR);
            if (($data['format'] ?? null) !== 'neural-network-php' || ($data['version'] ?? null) !== 1) {
                throw new InvalidArgumentException('Unknown checkpoint format or version.');
            }
            $batchSize = self::integer($data, 'batch_size', 1);
            $epoch = self::integer($data, 'epoch', 0);
            $seed = $data['seed'] ?? null;
            if ($seed !== null && !is_int($seed)) {
                throw new InvalidArgumentException('Invalid checkpoint seed.');
            }
            $records = $data['layers'] ?? null;
            if (!is_array($records) || $records === [] || !array_is_list($records)) {
                throw new InvalidArgumentException('Invalid checkpoint layer list.');
            }

            $layers = [];
            $parameterShapes = [];
            foreach ($records as $record) {
                [$layer, $parameterShapes[]] = self::decodeLayer($record);
                $layers[] = $layer;
            }
            $optimizer = self::decodeOptimizer($data['optimizer'] ?? [], $parameterShapes);
            $loss = match ($data['loss'] ?? null) {
                'mse' => new MSE(),
                'crossentropy' => new CrossEntropy(true),
                default => throw new InvalidArgumentException('Unknown checkpoint loss.'),
            };
            $scheduler = isset($data['scheduler']) ? ReduceLROnPlateau::fromArray($data['scheduler']) : null;
            return [$layers, $optimizer, $loss, $batchSize, $seed, $epoch, $scheduler];
        } catch (\JsonException | InvalidArgumentException | \TypeError $exception) {
            throw new RuntimeException('Invalid checkpoint: ' . $exception->getMessage(), 0, $exception);
        }
    }

    /** @return array{LayerInterface, ?array} */
    private static function decodeLayer(array $record): array {
        $params = $record['params'] ?? [];
        $random = new Randomizer(new Mt19937(0));
        $shape = null;
        switch ($record['type'] ?? null) {
            case 'dense':
                $in = self::integer($params, 'input_size', 1);
                $out = self::integer($params, 'output_size', 1);
                self::requireShape($params, 'weights', [$out, $in]);
                self::requireShape($params, 'biases', [$out]);
                $activation = $params['activation'] ?? '';
                $class = self::ACTIVATIONS[$activation] ?? null;
                if ($class === null) {
                    throw new InvalidArgumentException('Unknown activation.');
                }
                $options = self::numbers($params['activation_options'] ?? [], match ($activation) {
                    'elu', 'leaky-relu', 'prelu' => 1,
                    'hardtanh' => 2,
                    default => 0,
                });
                $params['activation'] = $class;
                $params['activation_options'] = $options;
                $layer = new Dense($in, $out, new $class(...$options), random: $random);
                $optimizedBiases = $out;
                if ($activation === 'prelu') {
                    self::requireShape($params, 'activation_slopes', [$out]);
                    $optimizedBiases += $out;
                }
                $shape = [[$out, $in], [$optimizedBiases]];
                break;
            case 'conv2d':
                $in = self::integer($params, 'in_channels', 1);
                $out = self::integer($params, 'out_channels', 1);
                $kernel = self::integer($params, 'kernel_size', 1);
                self::requireShape($params, 'filters', [$out, $in, $kernel, $kernel]);
                self::requireShape($params, 'biases', [$out]);
                $layer = new Conv2D($in, $out, $kernel, self::integer($params, 'stride', 1),
                    self::integer($params, 'padding', 0), $random);
                $shape = [[$out, $in * $kernel * $kernel], [$out]];
                break;
            case 'batch_normalization':
                $features = self::integer($params, 'num_features', 1);
                foreach (['gamma', 'beta', 'running_mean', 'running_var'] as $name) {
                    self::requireShape($params, $name, [$features]);
                }
                if (min($params['running_var']) < 0) {
                    throw new InvalidArgumentException('Variance must be non-negative.');
                }
                $layer = new BatchNormalization($features, self::number($params['momentum'] ?? null));
                $shape = [[1, $features], [$features]];
                break;
            case 'dropout':
                $layer = new Dropout(self::number($params['rate'] ?? null));
                break;
            case 'flatten':
                $layer = new Flatten();
                break;
            default:
                throw new InvalidArgumentException('Unknown checkpoint layer.');
        }
        $layer->setParams($params);
        return [$layer, $shape];
    }

    private static function decodeOptimizer(array $record, array $shapes): CheckpointableOptimizer {
        $type = $record['type'] ?? '';
        $class = self::OPTIMIZERS[$type] ?? null;
        if ($class === null) {
            throw new InvalidArgumentException('Unknown checkpoint optimizer.');
        }
        $config = self::numbers($record['config'] ?? [], match ($type) {
            'sgd', 'nesterov' => 4, 'adam', 'radam' => 5, 'adamw', 'nadam' => 6, 'rmsprop' => 3, 'adagrad' => 2,
        });
        $optimizer = new $class(...$config);
        $state = $record['state'] ?? null;
        if (!is_array($state)) {
            throw new InvalidArgumentException('Missing optimizer state.');
        }
        foreach ($state as $index => $entry) {
            if (!is_int($index) || !isset($shapes[$index])) {
                throw new InvalidArgumentException('Invalid optimizer layer index.');
            }
            [$weights, $biases] = $shapes[$index];
            if ($optimizer instanceof Adam) {
                self::integer($entry, 'step', 1);
                if ($optimizer instanceof Nadam) {
                    $product = self::number($entry['mu_product'] ?? null);
                    if ($product < 0.0 || $product >= 1.0) {
                        throw new InvalidArgumentException('Invalid Nadam momentum product.');
                    }
                }
                self::requireShape($entry, 'weights', [...$weights, 2]);
                self::requireShape($entry, 'biases', [...$biases, 2]);
                foreach ($entry['weights'] as $row) {
                    self::validateMoments($row);
                }
                self::validateMoments($entry['biases']);
            } elseif ($optimizer instanceof Nesterov || $optimizer instanceof Adagrad) {
                self::requireShape($entry, 'weights', $weights);
                self::requireShape($entry, 'biases', $biases);
                if ($optimizer instanceof Adagrad) {
                    foreach ([...$entry['weights'], $entry['biases']] as $row) {
                        if (min($row) < 0) {
                            throw new InvalidArgumentException('Invalid Adagrad accumulator.');
                        }
                    }
                }
            } elseif (TensorShape::of($entry, 'Optimizer state') !== $weights) {
                throw new InvalidArgumentException('Invalid optimizer state shape.');
            } elseif ($optimizer instanceof RMSProp) {
                foreach ($entry as $row) {
                    if (min($row) < 0) {
                        throw new InvalidArgumentException('Invalid RMSProp state.');
                    }
                }
            }
        }
        $optimizer->setState($state);
        return $optimizer;
    }

    private static function validateMoments(array $moments): void {
        foreach ($moments as $pair) {
            if ($pair[1] < 0) {
                throw new InvalidArgumentException('Invalid second moment.');
            }
        }
    }

    private static function typeOf(object $object, array $types): string {
        $type = array_search(get_class($object), $types, true);
        if ($type === false) {
            throw new InvalidArgumentException('Checkpoint does not support ' . get_class($object) . '.');
        }
        return $type;
    }

    private static function requireShape(array $data, string $key, array $shape): void {
        if (TensorShape::of($data[$key] ?? null, $key) !== $shape) {
            throw new InvalidArgumentException("Invalid $key shape.");
        }
    }

    private static function integer(array $data, string $key, int $minimum): int {
        $value = $data[$key] ?? null;
        if (!is_int($value) || $value < $minimum) {
            throw new InvalidArgumentException("Invalid $key.");
        }
        return $value;
    }

    private static function number(mixed $value): float {
        TensorShape::of($value);
        if (is_array($value)) {
            throw new InvalidArgumentException('Expected a finite number.');
        }
        return $value;
    }

    private static function numbers(array $values, int $count): array {
        if (!array_is_list($values) || count($values) !== $count) {
            throw new InvalidArgumentException('Invalid numeric configuration.');
        }
        return array_map(self::number(...), $values);
    }
}
