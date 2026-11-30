<?php
declare (strict_types = 1);

namespace NeuralNetwork\Helper;

use InvalidArgumentException;
use Tensor\Matrix as TensorMatrix;

class Matrix {
    private static ?string $backend = null;
    private static ?bool $rindowAvailable = null;
    private static ?bool $gpuAvailable = null;
    private static ?\Rindow\Math\Matrix\MatrixOperator $matrixOperator = null;
    private static ?\Rindow\Math\Matrix\LinearAlgebraCL $gpu = null;
    private static bool $verbose = false;
    private static ?string $preferredBackend = null;

    private static function detectBackend(): string {
        if (self::$backend === null) {
            self::$backend = self::$preferredBackend ?? match (true) {
                self::isGpuAvailable() => 'opencl',
                self::isTensorAvailable() => 'tensor',
                self::isRindowAvailable() && self::$matrixOperator->isAdvanced() => 'rindow',
                default => 'php',
            };
            if (self::$verbose) {
                echo '[Matrix] Backend: ' . self::$backend . "\n";
            }
        }
        return self::$backend;
    }

    public static function isRindowAvailable(): bool {
        if (self::$rindowAvailable === null) {
            self::$rindowAvailable = false;
            if (class_exists(\Rindow\Math\Matrix\MatrixOperator::class)) {
                try {
                    $operator = new \Rindow\Math\Matrix\MatrixOperator();
                    $probe = $operator->array([[1.0]]);
                    self::$rindowAvailable = (float) $operator->la()->gemm($probe, $probe)->toArray()[0][0] === 1.0;
                    self::$matrixOperator = $operator;
                } catch (\Throwable $error) {
                    if (self::$verbose) {
                        echo '[Matrix] Rindow CPU unavailable: ' . $error->getMessage() . "\n";
                    }
                }
            }
        }
        return self::$rindowAvailable;
    }

    public static function isTensorAvailable(): bool {
        return extension_loaded('tensor') && class_exists(TensorMatrix::class);
    }

    public static function isGpuAvailable(): bool {
        if (self::$gpuAvailable === null) {
            self::$gpuAvailable = false;
            if (self::isRindowAvailable()) {
                try {
                    $gpu = self::$matrixOperator->laAccelerated('clblast', [
                        'deviceType' => \Interop\Polite\Math\Matrix\OpenCL::CL_DEVICE_TYPE_GPU,
                    ]);
                    $probe = $gpu->array(self::$matrixOperator->array([[1.0]]));
                    $result = $gpu->toNDArray($gpu->gemm($probe, $probe))->toArray();
                    self::$gpu = $gpu;
                    self::$gpuAvailable = (float) $result[0][0] === 1.0;
                } catch (\Throwable $error) {
                    if (self::$verbose) {
                        echo '[Matrix] OpenCL GPU unavailable: ' . $error->getMessage() . "\n";
                    }
                }
            }
        }
        return self::$gpuAvailable;
    }

    public static function getBackendInfo(): array {
        $backend = self::detectBackend();
        return [
            'backend' => $backend,
            'gpu_enabled' => $backend === 'opencl',
            'gpu_available' => self::isGpuAvailable(),
            'rindow_available' => self::isRindowAvailable(),
            'rindow_native' => self::isRindowAvailable() && self::$matrixOperator->isAdvanced(),
            'tensor_available' => self::isTensorAvailable(),
            'description' => match ($backend) {
                'opencl' => 'OpenCL GPU matrix multiplication via Rindow and CLBlast',
                'rindow' => self::$matrixOperator->isAdvanced()
                    ? 'Rindow native CPU matrix multiplication' : 'Rindow PHP CPU matrix multiplication',
                'tensor' => 'CPU optimization via Tensor extension',
                'php' => 'Pure PHP implementation',
            },
        ];
    }

    public static function setPreferredBackend(?string $backend): void {
        $available = match ($backend) {
            null, 'php' => true,
            'opencl' => self::isGpuAvailable(),
            'rindow' => self::isRindowAvailable(),
            'tensor' => self::isTensorAvailable(),
            default => throw new InvalidArgumentException("Unknown backend: $backend."),
        };
        if (!$available) {
            throw new InvalidArgumentException("Backend $backend is unavailable.");
        }
        self::$preferredBackend = $backend;
        self::$backend = null;
    }

    /**
     * Enable or disable verbose logging
     */
    public static function setVerbose(bool $verbose): void {
        self::$verbose = $verbose;
    }

    // ==================== Matrix Operations ====================

    public static function multiply(array $a, array $b): array {
        [, $columns] = self::matrixShape($a);
        [$rows] = self::matrixShape($b);
        if ($columns !== $rows) {
            throw new InvalidArgumentException('Matrix dimensions mismatch for multiplication.');
        }

        return match (self::detectBackend()) {
            'opencl' => self::multiplyRindow($a, $b, true),
            'rindow' => self::multiplyRindow($a, $b, false),
            'tensor' => TensorMatrix::quick($a)->matmul(TensorMatrix::quick($b))->asArray(),
            default => self::multiplyPHP($a, $b),
        };
    }

    private static function multiplyRindow(array $a, array $b, bool $gpu): array {
        $operator = self::$matrixOperator;
        $dtype = $gpu ? \Interop\Polite\Math\Matrix\NDArray::float32 : \Interop\Polite\Math\Matrix\NDArray::float64;
        $left = $operator->array($a, $dtype);
        $right = $operator->array($b, $dtype);
        if ($gpu) {
            $result = self::$gpu->gemm(self::$gpu->array($left), self::$gpu->array($right));
            return self::$gpu->toNDArray($result)->toArray();
        }
        return $operator->la()->gemm($left, $right)->toArray();
    }

    private static function multiplyPHP(array $a, array $b): array {
        $r1 = count($a);
        $c1 = count($a[0]);
        $c2 = count($b[0]);
        $bT = self::transposePHP($b);

        $result = [];
        for ($i = 0; $i < $r1; $i++) {
            $rowA = $a[$i];
            $resultRow = [];
            for ($j = 0; $j < $c2; $j++) {
                $rowB = $bT[$j];
                $sum = 0.0;
                for ($k = 0; $k < $c1; $k++) {
                    $sum += $rowA[$k] * $rowB[$k];
                }
                $resultRow[] = $sum;
            }
            $result[] = $resultRow;
        }
        return $result;
    }

    public static function add(array $a, array $b): array {
        self::checkDimensions($a, $b, 'addition');
        if (self::detectBackend() === 'tensor') {
            return TensorMatrix::quick($a)->add(TensorMatrix::quick($b))->asArray();
        }
        return self::addPHP($a, $b);
    }

    private static function addPHP(array $a, array $b): array {
        $result = [];
        $rows = count($a);
        $cols = count($a[0]);

        for ($i = 0; $i < $rows; $i++) {
            $row = [];
            for ($j = 0; $j < $cols; $j++) {
                $row[] = $a[$i][$j] + $b[$i][$j];
            }
            $result[] = $row;
        }
        return $result;
    }

    public static function subtract(array $a, array $b): array {
        self::checkDimensions($a, $b, 'subtraction');
        if (self::detectBackend() === 'tensor') {
            return TensorMatrix::quick($a)->subtract(TensorMatrix::quick($b))->asArray();
        }
        return self::subtractPHP($a, $b);
    }

    private static function subtractPHP(array $a, array $b): array {
        $result = [];
        $rows = count($a);
        $cols = count($a[0]);

        for ($i = 0; $i < $rows; $i++) {
            $row = [];
            for ($j = 0; $j < $cols; $j++) {
                $row[] = $a[$i][$j] - $b[$i][$j];
            }
            $result[] = $row;
        }
        return $result;
    }

    public static function hadamard(array $a, array $b): array {
        self::checkDimensions($a, $b, 'Hadamard product');
        if (self::detectBackend() === 'tensor') {
            return TensorMatrix::quick($a)->multiply(TensorMatrix::quick($b))->asArray();
        }
        return self::hadamardPHP($a, $b);
    }

    private static function hadamardPHP(array $a, array $b): array {
        $result = [];
        $rows = count($a);
        $cols = count($a[0]);

        for ($i = 0; $i < $rows; $i++) {
            $row = [];
            for ($j = 0; $j < $cols; $j++) {
                $row[] = $a[$i][$j] * $b[$i][$j];
            }
            $result[] = $row;
        }
        return $result;
    }

    public static function transpose(array $m): array {
        self::matrixShape($m);
        if (self::detectBackend() === 'tensor') {
            return TensorMatrix::quick($m)->transpose()->asArray();
        }
        return self::transposePHP($m);
    }

    private static function transposePHP(array $m): array {
        $result = [];
        $rows = count($m);
        $cols = count($m[0]);

        for ($j = 0; $j < $cols; $j++) {
            $row = [];
            for ($i = 0; $i < $rows; $i++) {
                $row[] = $m[$i][$j];
            }
            $result[] = $row;
        }
        return $result;
    }

    public static function clip(array $m, float $min, float $max): array {
        self::matrixShape($m);
        return self::clipPHP($m, $min, $max);
    }

    private static function clipPHP(array $m, float $min, float $max): array {
        $result = [];
        foreach ($m as $row) {
            $newRow = [];
            foreach ($row as $val) {
                $newRow[] = max($min, min($max, $val));
            }
            $result[] = $newRow;
        }
        return $result;
    }

    public static function scalarMultiply(array $matrix, float $scalar): array {
        self::matrixShape($matrix);
        return self::scalarMultiplyPHP($matrix, $scalar);
    }

    private static function scalarMultiplyPHP(array $matrix, float $scalar): array {
        $result = [];
        foreach ($matrix as $row) {
            $newRow = [];
            foreach ($row as $val) {
                $newRow[] = $val * $scalar;
            }
            $result[] = $newRow;
        }
        return $result;
    }

    public static function checkDimensions(array $a, array $b, string $operation): void {
        if (self::matrixShape($a) !== self::matrixShape($b)) {
            throw new InvalidArgumentException("Matrix dimensions mismatch for $operation.");
        }
    }

    private static function matrixShape(array $matrix): array {
        $shape = TensorShape::of($matrix, 'Matrix');
        if (count($shape) !== 2) {
            throw new InvalidArgumentException('Expected a two-dimensional matrix.');
        }
        return $shape;
    }
}
