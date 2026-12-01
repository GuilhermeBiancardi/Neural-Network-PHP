<?php
declare(strict_types=1);

namespace NeuralNetwork\Tests;

use NeuralNetwork\Activation\Mish;
use NeuralNetwork\Activation\SiLU;
use NeuralNetwork\Activation\Softplus;
use NeuralNetwork\Activation\Softsign;
use NeuralNetwork\Helper\Matrix;
use NeuralNetwork\Layer\{BatchNormalization, Conv2D, Dense};
use NeuralNetwork\Loss\{CrossEntropy, MSE};
use NeuralNetwork\Optimizer\{Adagrad, Adam, AdamW, Nadam, Nesterov, RAdam, SGD};
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

final class NumericsTest extends TestCase {
    protected function setUp(): void {
        Matrix::setPreferredBackend('php');
    }

    protected function tearDown(): void {
        Matrix::setPreferredBackend(null);
    }

    public static function losses(): iterable {
        yield 'multi-output MSE' => [new MSE(), [[0.2, -0.7], [0.9, 1.2]], [[0, 1], [1, 0]]];
        yield 'categorical logits' => [new CrossEntropy(true), [[1000, 999, 998], [-1000, -1001, -999]], [[1, 0, 0], [0.2, 0.3, 0.5]]];
    }

    #[DataProvider('losses')]
    public function testLossGradientMatchesFiniteDifference($loss, array $output, array $target): void {
        $gradient = $loss->calculateGradient($output, $target);
        foreach ($gradient as $i => $row) {
            foreach ($row as $j => $derivative) {
                $plus = $minus = $output;
                $plus[$i][$j] += 1e-5;
                $minus[$i][$j] -= 1e-5;
                $numeric = ($loss->calculate($plus, $target) - $loss->calculate($minus, $target)) / 2e-5;
                self::assertEqualsWithDelta($numeric, $derivative, 1e-7);
            }
        }
    }

    public function testCrossEntropyAveragesSamplesAndUsesStableLogits(): void {
        self::assertEqualsWithDelta(log(2), (new CrossEntropy())->calculate([[0.5, 0.25, 0.25]], [[1, 0, 0]]), 1e-12);
        self::assertEqualsWithDelta(2000, (new CrossEntropy(true))->calculate([[-1000, 1000]], [[1, 0]]), 1e-12);
    }

    public function testSoftmaxBackwardIncludesOffDiagonalTerms(): void {
        $layer = new Dense(2, 2, 'softmax');
        $params = $layer->getParams();
        $params['weights'] = [[0.2, -0.1], [0.3, 0.5]];
        $layer->setParams($params);
        $inputs = [[0.1, -0.3], [-0.4, 0.7]];
        $targets = [[0, 1], [1, 0]];
        $loss = new MSE();
        $output = $layer->forward($inputs, true);
        $grad = $layer->backward($loss->calculateGradient($output, $targets));
        $layer->updateParams(new SGD(1.0), 0);
        $weightGradient = $params['weights'][0][0] - $layer->getParams()['weights'][0][0];
        $plus = $minus = $params;
        $plus['weights'][0][0] += 1e-5;
        $minus['weights'][0][0] -= 1e-5;
        $layer->setParams($plus);
        $up = $loss->calculate($layer->forward($inputs), $targets);
        $layer->setParams($minus);
        $down = $loss->calculate($layer->forward($inputs), $targets);
        self::assertEqualsWithDelta(($up - $down) / 2e-5, $weightGradient, 1e-8);

        $layer->setParams($params);
        $plus = $minus = $inputs;
        $plus[1][1] += 1e-5;
        $minus[1][1] -= 1e-5;
        $up = $loss->calculate($layer->forward($plus), $targets);
        $down = $loss->calculate($layer->forward($minus), $targets);
        self::assertEqualsWithDelta(($up - $down) / 2e-5, $grad[1][1], 1e-8);
    }

    public function testConvolutionParameterGradientSumsAcrossSamples(): void {
        $layer = new Conv2D(1, 1, 1);
        $params = $layer->getParams();
        $params['filters'] = [[[[0.3]]]];
        $layer->setParams($params);
        $input = [[[[1, 2]]], [[[3, 4]]]];
        $layer->forward($input, true);
        $inputGradient = $layer->backward([[[[1, 2]]], [[[0, -1]]]]);
        $layer->updateParams(new SGD(0.1), 0);

        self::assertEqualsWithDelta(0.2, $layer->getParams()['filters'][0][0][0][0], 1e-12);
        self::assertEqualsWithDelta(-0.2, $layer->getParams()['biases'][0], 1e-12);
        self::assertEqualsWithDelta(-0.3, $inputGradient[1][0][0][1], 1e-12);
    }

    public function testBatchNormalizationGradientMatchesFiniteDifference(): void {
        $layer = new BatchNormalization(1);
        $inputs = [[-1.0], [0.2], [2.0]];
        $targets = [[0.4], [0.1], [-0.5]];
        $loss = new MSE();
        $output = $layer->forward($inputs, true);
        $gradient = $layer->backward($loss->calculateGradient($output, $targets));
        $plus = $minus = $inputs;
        $plus[1][0] += 1e-5;
        $minus[1][0] -= 1e-5;
        $up = $loss->calculate($layer->forward($plus, true), $targets);
        $down = $loss->calculate($layer->forward($minus, true), $targets);
        self::assertEqualsWithDelta(($up - $down) / 2e-5, $gradient[1][0], 1e-8);
    }

    public function testSiLUDerivativeAndExtremeInputs(): void {
        $activation = new SiLU();
        $values = [-3.0, -1.0, 0.0, 1.0, 3.0];
        $derivatives = $activation->derivative([$values])[0];
        foreach ($values as $i => $value) {
            $higher = $activation->activate([[$value + 1e-5]])[0][0];
            $lower = $activation->activate([[$value - 1e-5]])[0][0];
            self::assertEqualsWithDelta(($higher - $lower) / 2e-5, $derivatives[$i], 1e-8);
        }
        self::assertEqualsWithDelta([0.0, PHP_FLOAT_MAX], $activation->activate([[-PHP_FLOAT_MAX, PHP_FLOAT_MAX]])[0], 0.0);
        self::assertSame([0.0, 1.0], $activation->derivative([[-PHP_FLOAT_MAX, PHP_FLOAT_MAX]])[0]);
    }

    public function testSoftplusIsStableAndDerivativeMatchesFiniteDifference(): void {
        $activation = new Softplus();
        self::assertSame([[0.0, 1000.0]], $activation->activate([[-1000.0, 1000.0]]));
        $values = [-2.0, 0.0, 2.0];
        $derivatives = $activation->derivative([$values])[0];
        foreach ($values as $index => $value) {
            $higher = $activation->activate([[$value + 1e-5]])[0][0];
            $lower = $activation->activate([[$value - 1e-5]])[0][0];
            self::assertEqualsWithDelta(($higher - $lower) / 2e-5, $derivatives[$index], 1e-8);
        }
    }

    public function testPReLULearnsOneSlopePerNeuronAndCloneKeepsItsState(): void {
        $layer = new Dense(1, 2, 'prelu');
        $params = $layer->getParams();
        $params['weights'] = [[1.0], [-1.0]];
        $layer->setParams($params);
        $copy = clone $layer;
        self::assertSame([[-0.5, 2.0], [1.0, -0.25]], $layer->forward([[-2.0], [1.0]], true));

        $layer->backward([[1.0, 1.0], [1.0, 1.0]]);
        $layer->updateParams(new SGD(0.1, weightDecay: 0.5), 0);
        self::assertEqualsWithDelta([0.45, 0.35], $layer->getParams()['activation_slopes'], 1e-12);
        self::assertSame([0.25, 0.25], $copy->getParams()['activation_slopes']);
    }

    public function testAdagradAccumulatesSquaredGradientsSeparately(): void {
        $optimizer = new Adagrad(0.1);
        $weights = [[1.0]];
        $biases = [1.0];
        $optimizer->update(0, $weights, $biases, [[3.0]], [-4.0]);
        $optimizer->update(0, $weights, $biases, [[4.0]], [3.0]);
        self::assertEqualsWithDelta(0.82, $weights[0][0], 1e-9);
        self::assertEqualsWithDelta(1.04, $biases[0], 1e-9);
        self::assertSame(['weights' => [[25.0]], 'biases' => [25.0]], $optimizer->getState()[0]);
    }

    public function testMishAndSoftsignGradients(): void {
        foreach ([new Mish(), new Softsign()] as $activation) {
            foreach ([-2.0, 0.0, 2.0] as $point) {
                $higher = $activation->activate([[$point + 1e-6]])[0][0];
                $lower = $activation->activate([[$point - 1e-6]])[0][0];
                self::assertEqualsWithDelta(($higher - $lower) / 2e-6, $activation->derivative([[$point]])[0][0], 2e-6);
            }
            self::assertTrue(is_finite($activation->activate([[PHP_FLOAT_MAX]])[0][0]));
            self::assertTrue(is_finite($activation->derivative([[-PHP_FLOAT_MAX]])[0][0]));
        }
    }

    public function testNadamWithConstantMomentumSchedule(): void {
        $optimizer = new Nadam(0.1, beta1: 0.5, beta2: 0.5, momentumDecay: 0.0);
        $weights = [[1.0]];
        $biases = [1.0];
        $optimizer->update(0, $weights, $biases, [[2.0]], [-2.0]);
        self::assertEqualsWithDelta(1.0 - 0.1 * (2.0 + 0.25 / 0.9375) / 2.0, $weights[0][0], 1e-8);
        self::assertEqualsWithDelta(1.0 + 0.1 * (2.0 + 0.25 / 0.9375) / 2.0, $biases[0], 1e-8);
        $optimizer->update(0, $weights, $biases, [[1.0]], [-1.0]);
        self::assertSame(0.0625, $optimizer->getState()[0]['mu_product']);
    }

    public function testRAdamWarmupAndRectification(): void {
        $optimizer = new RAdam(0.1);
        $weights = [[1.0]];
        $biases = [1.0];
        for ($step = 1; $step <= 5; $step++) {
            $optimizer->update(0, $weights, $biases, [[2.0]], [-2.0]);
            self::assertEqualsWithDelta(1.0 - 0.2 * $step, $weights[0][0], 1e-10);
        }
        $optimizer->update(0, $weights, $biases, [[2.0]], [-2.0]);
        self::assertEqualsWithDelta(-0.0025821128, $weights[0][0], 1e-8);
        self::assertEqualsWithDelta(2.0025821128, $biases[0], 1e-8);
    }

    public function testNesterovUsesMomentumForWeightsAndBiases(): void {
        $optimizer = new Nesterov(0.1, 0.5);
        $weights = [[1.0]];
        $biases = [1.0];
        $optimizer->update(0, $weights, $biases, [[2.0]], [-1.0]);
        self::assertEqualsWithDelta(0.7, $weights[0][0], 1e-12);
        self::assertEqualsWithDelta(1.15, $biases[0], 1e-12);
        $optimizer->update(0, $weights, $biases, [[1.0]], [0.5]);
        self::assertEqualsWithDelta(0.5, $weights[0][0], 1e-12);
        self::assertEqualsWithDelta(1.10, $biases[0], 1e-12);
    }

    public function testAdamBiasCorrectionAndIndependentLayerSteps(): void {
        $optimizer = new Adam(0.1, 0.5, 0.5);
        $weights = [[1.0]];
        $biases = [1.0];
        $optimizer->update(0, $weights, $biases, [[2.0]], [-2.0]);
        self::assertEqualsWithDelta(0.9, $weights[0][0], 1e-8);
        self::assertEqualsWithDelta(1.1, $biases[0], 1e-8);
        $optimizer->update(1, $weights, $biases, [[2.0]], [2.0]);
        self::assertEqualsWithDelta(0.8, $weights[0][0], 1e-8);
        $optimizer->update(0, $weights, $biases, [[1.0]], [-1.0]);
        self::assertEqualsWithDelta(0.8 - 0.1 * (1 / 0.75) / (sqrt(1.5 / 0.75) + 1e-8), $weights[0][0], 1e-8);
    }

    public function testAdamWAppliesDecoupledWeightDecay(): void {
        $optimizer = new AdamW(0.1, weightDecay: 0.2);
        $weights = [[2.0]];
        $biases = [2.0];
        $optimizer->update(0, $weights, $biases, [[1.0]], [1.0]);
        self::assertEqualsWithDelta(1.86, $weights[0][0], 1e-8);
        self::assertEqualsWithDelta(1.9, $biases[0], 1e-8);
    }

    public function testBackendParityForInstalledBackends(): void {
        $left = [[1.3, -2, 3], [4, 5, 6]];
        $right = [[2, 1], [4, 3], [6, 5]];
        $reference = Matrix::multiply($left, $right);
        self::assertEqualsWithDelta(12.6, $reference[0][0], 1e-10);
        foreach (['php' => true, 'rindow' => Matrix::isRindowAvailable(), 'opencl' => Matrix::isGpuAvailable(),
                  'tensor' => Matrix::isTensorAvailable()] as $backend => $available) {
            if (!$available) {
                continue;
            }
            Matrix::setPreferredBackend($backend);
            self::assertSame($backend === 'opencl', Matrix::getBackendInfo()['gpu_enabled']);
            self::assertEqualsWithDelta($reference, Matrix::multiply($left, $right), 1e-5);
        }
    }
}
