<?php
declare(strict_types=1);

namespace NeuralNetwork\Tests;

use InvalidArgumentException;
use NeuralNetwork;
use NeuralNetwork\Activation\ELU;
use NeuralNetwork\Helper\Matrix;
use NeuralNetwork\Layer\{BatchNormalization, Conv2D, Dense, Dropout, Flatten};
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;
use Random\Engine\Mt19937;
use Random\Randomizer;
use RuntimeException;
use NeuralNetwork\Scheduler\ReduceLROnPlateau;

final class NetworkTest extends TestCase {
    private function withCheckpoint(callable $test): void {
        $path = tempnam(sys_get_temp_dir(), 'nn-test-');
        try {
            $test($path);
        } finally {
            unlink($path);
        }
    }

    protected function setUp(): void {
        Matrix::setPreferredBackend('php');
    }

    protected function tearDown(): void {
        Matrix::setPreferredBackend(null);
    }

    public function testCheckpointPreservesAllLayersAndResumesSeededTraining(): void {
        $rng = new Randomizer(new Mt19937(42));
        $network = new NeuralNetwork([
            new Conv2D(1, 2, 2, padding: 1, random: $rng),
            new Flatten(),
            new BatchNormalization(18, 0.5),
            new Dropout(0.2),
            new Dense(18, 2, new ELU(0.2), random: $rng),
        ]);
        $inputs = [[[[1, -2], [3, 4]]], [[[2, -1], [0, 5]]], [[[3, 0], [1, 6]]]];
        $targets = [[0, 1], [1, 0], [0.5, 0.5]];
        $network->configure(['optimizer' => 'adamw', 'seed' => 10, 'batch_size' => 2]);
        $network->train($inputs, $targets, 3);

        $this->withCheckpoint(function (string $path) use ($network, $inputs, $targets): void {
            $network->save($path);
            $reloaded = NeuralNetwork::load($path);
            self::assertSame($network->predict($inputs), $reloaded->predict($inputs));
            self::assertSame($network->train($inputs, $targets, 2), $reloaded->train($inputs, $targets, 2));
            self::assertSame($network->predict($inputs), $reloaded->predict($inputs));
        });
    }

    public function testCheckpointRejectsClassNamesAndInvalidShapes(): void {
        $this->withCheckpoint(function (string $path): void {
            $network = new NeuralNetwork([new Dense(1, 1, 'linear')]);
            $network->save($path);
            $data = json_decode(file_get_contents($path), true, flags: JSON_THROW_ON_ERROR);
            $badActivation = $data;
            $badActivation['layers'][0]['params']['activation'] = \DateTime::class;
            $data['layers'][0]['params']['input_size'] = 1000000;
            foreach ([json_encode($badActivation), json_encode($data), 'truncated', 'a:0:{}'] as $invalid) {
                file_put_contents($path, $invalid);
                try {
                    NeuralNetwork::load($path);
                    self::fail('Invalid checkpoint accepted.');
                } catch (RuntimeException $error) {
                    self::assertStringContainsString('Invalid checkpoint', $error->getMessage());
                }
            }
        });
    }

    public function testValidationEarlyStoppingRestoresBestModelAndEpoch(): void {
        $layer = new Dense(1, 1, 'linear');
        $params = $layer->getParams();
        $params['weights'] = [[0.0]];
        $layer->setParams($params);
        $network = new NeuralNetwork([$layer], 0.25);
        $history = $network->train([[0]], [[1]], 10, patience: 2,
            validationData: ['inputs' => [[0]], 'targets' => [[0]]]);

        self::assertCount(3, $history);
        self::assertEqualsWithDelta(0.25, $history[0]['validation_loss'], 1e-12);
        self::assertEqualsWithDelta(0.5, $network->predict([0])[0], 1e-12);
        self::assertSame(2, $network->train([[0]], [[1]], 1)[0]['epoch']);
    }

    public function testIncompleteBatchHasProportionalWeight(): void {
        $layer = new Dense(1, 1, 'linear');
        $network = new NeuralNetwork([$layer], 1e-20);
        $network->configure(['batch_size' => 2, 'seed' => 1]);
        $history = $network->train([[0], [0], [0]], [[0], [3], [0]], 1);
        self::assertEqualsWithDelta(3.0, $history[0]['loss'], 1e-12);
    }

    public function testXorConvergesWithCategoricalLoss(): void {
        $random = new Randomizer(new Mt19937(42));
        $network = new NeuralNetwork([
            new Dense(2, 8, 'tanh', random: $random),
            new Dense(8, 2, 'softmax', random: $random),
        ]);
        $network->configure(['seed' => 42, 'loss' => 'crossentropy', 'optimizer' => 'adam', 'learning_rate' => 0.03]);
        $inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];
        $targets = [[1, 0], [0, 1], [0, 1], [1, 0]];
        $network->train($inputs, $targets, 500);
        foreach ($network->predict($inputs) as $i => $row) {
            self::assertGreaterThan(0.99, $row[array_search(1, $targets[$i], true)]);
        }
    }

    public function testMultiOutputRegressionConvergesWithIncompleteBatch(): void {
        $random = new Randomizer(new Mt19937(17));
        $model = new NeuralNetwork([new Dense(1, 2, 'linear', random: $random)]);
        $model->configure(['optimizer' => 'adam', 'learning_rate' => 0.02, 'batch_size' => 2, 'seed' => 17]);
        $inputs = [[-1], [0], [1]];
        $targets = [[-1, 2], [1, 1], [3, 0]];
        $model->train($inputs, $targets, 300);
        self::assertEqualsWithDelta([2.0, 0.5], $model->predict([0.5]), 1e-6);
    }

    public static function optimizers(): iterable {
        yield 'SGD momentum' => [['optimizer' => 'sgd', 'learning_rate' => 0.05, 'momentum' => 0.8]];
        yield 'RMSProp cache' => [['optimizer' => 'rmsprop']];
        yield 'Adam moments' => [['optimizer' => 'adam']];
        yield 'Nesterov buffers with SiLU' => [['optimizer' => 'nesterov', 'momentum' => 0.8], 'silu'];
        yield 'Adagrad accumulators with PReLU' => [['optimizer' => 'adagrad', 'learning_rate' => 0.1], 'prelu'];
        yield 'Adam moments with Softplus' => [['optimizer' => 'adam'], 'softplus'];
        yield 'Nadam momentum schedule with Mish' => [['optimizer' => 'nadam'], 'mish'];
        yield 'RAdam moments with Softsign' => [['optimizer' => 'radam'], 'softsign'];
    }

    #[DataProvider('optimizers')]
    public function testCheckpointPreservesOptimizerState(array $options, string $activation = 'linear'): void {
        $random = new Randomizer(new Mt19937(7));
        $network = new NeuralNetwork([new Flatten(), new Dense(1, 1, $activation, random: $random)]);
        $network->configure($options + ['seed' => 1]);
        $inputs = [[-1], [2]];
        $targets = [[3], [5]];
        $network->train($inputs, $targets, 2);

        $this->withCheckpoint(function (string $path) use ($network, $inputs, $targets): void {
            $network->save($path);
            $reloaded = NeuralNetwork::load($path);
            self::assertSame($network->train($inputs, $targets, 2), $reloaded->train($inputs, $targets, 2));
            self::assertSame($network->predict($inputs), $reloaded->predict($inputs));
        });
    }

    public function testPlateauSchedulerResumesPendingReductionFromCheckpoint(): void {
        $network = new NeuralNetwork([new Dense(1, 1, 'linear')]);
        $network->configure(['optimizer' => 'adam', 'learning_rate' => 0.1, 'seed' => 1,
            'scheduler' => new ReduceLROnPlateau(factor: 0.5, patience: 1)]);
        $validation = ['inputs' => [[0]], 'targets' => [[-1]]];
        $first = $network->train([[0]], [[1]], 2, validationData: $validation);
        self::assertSame(0.1, $first[1]['next_learning_rate']);

        $this->withCheckpoint(function (string $path) use ($network, $validation): void {
            $network->save($path);
            $reloaded = NeuralNetwork::load($path);
            $next = $network->train([[0]], [[1]], 2, validationData: $validation);
            self::assertSame($next, $reloaded->train([[0]], [[1]], 2, validationData: $validation));
            self::assertSame(0.1, $next[0]['learning_rate']);
            self::assertSame(0.05, $next[0]['next_learning_rate']);
            self::assertSame(0.05, $next[1]['learning_rate']);
            self::assertSame($network->predict([0]), $reloaded->predict([0]));
        });
    }

    public function testPlateauSchedulerRequiresValidationData(): void {
        $network = new NeuralNetwork([new Dense(1, 1, 'linear')]);
        $network->configure(['scheduler' => new ReduceLROnPlateau()]);
        $this->expectException(InvalidArgumentException::class);
        $network->train([[0]], [[1]], 1);
    }

    public static function badDatasets(): iterable {
        yield 'empty' => [[], []];
        yield 'ragged' => [[[1], [2, 3]], [[0], [1]]];
        yield 'target count' => [[[1], [2]], [[0]]];
        yield 'infinity' => [[[INF]], [[0]]];
        yield 'NaN' => [[[1]], [[NAN]]];
        yield 'wrong input size' => [[[1, 2]], [[0]]];
        yield 'wrong output size' => [[[1]], [[0, 1]]];
    }

    #[DataProvider('badDatasets')]
    public function testInvalidDatasetFailsBeforeUpdating(array $inputs, array $targets): void {
        $layer = new Dense(1, 1);
        $network = new NeuralNetwork([$layer]);
        $original = $layer->getParams();
        $this->expectException(InvalidArgumentException::class);
        try {
            $network->train($inputs, $targets, 1);
        } finally {
            self::assertSame($original, $layer->getParams());
        }
    }

    public function testInvalidClassificationConfigurationFailsEarly(): void {
        $network = new NeuralNetwork([new Dense(1, 2, 'sigmoid')]);
        $this->expectException(InvalidArgumentException::class);
        $network->configure(['loss' => 'crossentropy']);
    }

    public function testNonFiniteOptimizerUpdateRollsBackWholeBatch(): void {
        $first = new Dense(1, 1, 'linear');
        $second = new Dense(1, 1, 'linear');
        foreach ([$first, $second] as $layer) {
            $params = $layer->getParams();
            $params['weights'] = [[1.0]];
            $layer->setParams($params);
        }
        $original = [$first->getParams(), $second->getParams()];
        $model = new NeuralNetwork([$first, $second], PHP_FLOAT_MAX);
        $this->expectException(InvalidArgumentException::class);
        try {
            $model->train([[0.1]], [[-2]], 1);
        } finally {
            self::assertSame($original, [$first->getParams(), $second->getParams()]);
        }
    }
}
