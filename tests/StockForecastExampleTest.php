<?php
declare(strict_types=1);

namespace NeuralNetwork\Tests;

use DateTimeImmutable;
use PHPUnit\Framework\TestCase;

final class StockForecastExampleTest extends TestCase {
    public function testCsvExampleReservesTheLastFiveRows(): void {
        $normal = $this->forecast(false);
        $changed = $this->forecast(true);

        self::assertStringContainsString('Treino: 69 amostras (2020-01-07 a 2020-03-15)', $normal);
        self::assertStringContainsString('MAE no teste', $normal);

        $pattern = '/^(2020-03-\d{2})\s+(\d+\.\d{2})\s+(\d+\.\d{2})/m';
        preg_match_all($pattern, $normal, $rows, PREG_SET_ORDER);
        preg_match_all($pattern, $changed, $changedRows, PREG_SET_ORDER);

        self::assertSame(['2020-03-16', '2020-03-17', '2020-03-18', '2020-03-19', '2020-03-20'], array_column($rows, 1));
        self::assertCount(5, $changedRows);
        self::assertSame($rows[0][2], $changedRows[0][2], 'A primeira previsão não pode depender dos preços de teste.');
        self::assertNotSame($rows[0][3], $changedRows[0][3]);
        self::assertStringNotContainsString('2099-01-01', $normal);
    }

    public function testForecastTrainsThroughTheLatestCloseAndPredictsTheFollowingSession(): void {
        $output = $this->forecast(false, '--forecast');

        self::assertStringContainsString('Treino: 74 amostras (2020-01-07 a 2020-03-20)', $output);
        self::assertStringContainsString('Último fechamento disponível (2020-03-20): 38.83', $output);
        self::assertMatchesRegularExpression('/Previsão para o pregão seguinte ao último registro: [0-9]+\.[0-9]{2}/', $output);
        self::assertStringNotContainsString('MAE no teste', $output);
        self::assertStringNotContainsString('2099-01-01', $output);
    }

    private function forecast(bool $changeHoldout, string ...$arguments): string {
        $file = tmpfile();
        self::assertIsResource($file);
        try {
            fputcsv($file, ['Date', 'Open', 'High', 'Low', 'Close', 'Volume'], escape: '');
            fputcsv($file, ['2099-01-01', 999, 1000, 998, 999, 1000], escape: '');
            $start = new DateTimeImmutable('2020-01-01');
            for ($i = 79; $i >= 0; $i--) {
                $close = 30.0 + $i * 0.1 + sin($i / 3) + ($changeHoldout && $i >= 75 ? 10 : 0);
                fputcsv($file, [$start->modify("+$i days")->format('Y-m-d'), $close - 0.15,
                    $close + 0.25, $close - 0.25, $close, 10000 + 25 * $i], escape: '');
            }
            fflush($file);

            $process = proc_open(
                [PHP_BINARY, __DIR__ . '/../examples/09_stock_price_forecast.php', '--csv=' . stream_get_meta_data($file)['uri'], ...$arguments],
                [1 => ['pipe', 'w'], 2 => ['pipe', 'w']],
                $pipes
            );
            self::assertIsResource($process);
            $output = stream_get_contents($pipes[1]);
            $error = stream_get_contents($pipes[2]);
            fclose($pipes[1]);
            fclose($pipes[2]);
            self::assertSame(0, proc_close($process), $error);
            self::assertSame('', $error);
            return $output;
        } finally {
            fclose($file);
        }
    }
}
