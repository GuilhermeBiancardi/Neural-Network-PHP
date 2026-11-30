<?php
declare(strict_types=1);

namespace NeuralNetwork\Data;

use Random\Randomizer;

class DataLoader {
    private array $indices;

    public function __construct(
        private readonly array $inputs,
        private readonly array $targets,
        private readonly int $batchSize = 32,
        private readonly bool $shuffle = true
    ) {
        if (!array_is_list($inputs) || !array_is_list($targets) || count($inputs) !== count($targets) || $batchSize < 1) {
            throw new \InvalidArgumentException('Provide equally sized input and target lists and a positive batch size.');
        }
        $this->indices = array_keys($inputs);
        $this->shuffle();
    }

    public function getIterator(?Randomizer $random = null, bool $reshuffle = false): \Generator {
        $indices = $this->indices;
        if ($reshuffle) {
            if ($random === null) {
                shuffle($indices);
            } else {
                $indices = $random->shuffleArray($indices);
            }
        }

        for ($start = 0; $start < count($indices); $start += $this->batchSize) {
            $batchInputs = [];
            $batchTargets = [];
            foreach (array_slice($indices, $start, $this->batchSize) as $index) {
                $batchInputs[] = $this->inputs[$index];
                $batchTargets[] = $this->targets[$index];
            }
            yield [$batchInputs, $batchTargets];
        }
    }

    public function shuffle(): void {
        if ($this->shuffle) {
            shuffle($this->indices);
        }
    }

    public function count(): int {
        return (int) ceil(count($this->inputs) / $this->batchSize);
    }
}
