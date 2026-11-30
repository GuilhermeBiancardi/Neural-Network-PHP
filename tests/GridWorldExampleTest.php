<?php
declare(strict_types=1);

namespace NeuralNetwork\Tests;

use PHPUnit\Framework\TestCase;

final class GridWorldExampleTest extends TestCase {
    public function testSeededAgentReachesGoalThroughAdjacentOpenCells(): void {
        $process = proc_open(
            [PHP_BINARY, __DIR__ . '/../examples/12_reinforcement_gridworld.php', '--json'],
            [1 => ['pipe', 'w'], 2 => ['pipe', 'w']],
            $pipes
        );
        self::assertIsResource($process);
        $output = stream_get_contents($pipes[1]);
        $error = stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        self::assertSame(0, proc_close($process), $error);
        self::assertSame(1, preg_match('/^@grid (.+)$/m', $output, $match));
        $result = json_decode($match[1], true, flags: JSON_THROW_ON_ERROR);

        self::assertCount(400, $result['history']);
        self::assertCount(10, $result['map']);
        self::assertSame(array_fill(0, 10, 10), array_map(strlen(...), $result['map']));
        self::assertTrue($result['path']['success']);
        self::assertSame($result['trained']['total'], $result['baseline']['total']);
        self::assertGreaterThan($result['baseline']['successes'], $result['trained']['successes']);

        $width = strlen($result['map'][0]);
        $path = $result['path']['path'];
        self::assertSame('S', $result['map'][0][$path[0]]);
        self::assertCount($result['path']['steps'] + 1, $path);
        foreach ($path as $index => $state) {
            $row = intdiv($state, $width);
            $column = $state % $width;
            self::assertNotSame('#', $result['map'][$row][$column]);
            if ($index > 0) {
                $previous = $path[$index - 1];
                $distance = abs($row - intdiv($previous, $width)) + abs($column - $previous % $width);
                self::assertSame(1, $distance, 'A política padrão deve avançar sem colisões ou saltos.');
            }
        }
        self::assertSame('G', $result['map'][$row][$column]);
    }
}
