<?php
declare(strict_types=1);

require_once __DIR__ . '/../NeuralNetwork.class.php';

use NeuralNetwork\Layer\Dense;

const LOOKBACK = 5;
const HOLDOUT = 5;
const MIN_TRAIN_SAMPLES = 60;
const MARKET_TIMEZONE = 'America/Sao_Paulo';
const FIELDS = ['date', 'open', 'high', 'low', 'close', 'volume'];

function loadBrapi(string $ticker): array {
    $token = getenv('BRAPI_TOKEN');
    if ($token !== false && preg_match('/[\r\n]/', $token)) {
        throw new RuntimeException('BRAPI_TOKEN inválido.');
    }
    $headers = "Accept: application/json\r\n";
    if ($token !== false && $token !== '') {
        $headers .= "Authorization: Bearer $token\r\n";
    }
    $context = stream_context_create(['http' => [
        'header' => $headers,
        'timeout' => 20,
        'follow_location' => 0,
    ]]);
    $url = 'https://brapi.dev/api/quote/' . rawurlencode($ticker) . '?range=1y&interval=1d';
    $response = @file_get_contents($url, context: $context);
    if ($response === false) {
        throw new RuntimeException('Falha ao consultar a brapi. Verifique a conexão e o acesso ao ticker ou use --csv.');
    }
    $result = json_decode($response, true, flags: JSON_THROW_ON_ERROR)['results'][0] ?? [];
    $records = $result['historicalDataPrice'] ?? [];
    $timezone = new DateTimeZone(MARKET_TIMEZONE);
    foreach ($records as &$row) {
        if (!is_int($row['date'] ?? null)) {
            throw new RuntimeException('Data de pregão inválida na resposta da brapi.');
        }
        $row['date'] = (new DateTimeImmutable('@' . $row['date']))->setTimezone($timezone)->format('Y-m-d');
    }
    unset($row);
    return [$records, (string) ($result['currency'] ?? '')];
}

function loadCsv(string $path): array {
    $file = @fopen($path, 'rb');
    if ($file === false) {
        throw new RuntimeException("Não foi possível abrir o CSV: $path");
    }
    try {
        $header = fgetcsv($file, escape: '');
        if ($header === false) {
            throw new RuntimeException('CSV vazio.');
        }
        $header[0] = preg_replace('/^\xEF\xBB\xBF/', '', (string) $header[0]);
        $header = array_map(fn($column) => strtolower(trim((string) $column)), $header);
        if (array_diff(FIELDS, $header) !== [] || count(array_unique($header)) !== count($header)) {
            throw new RuntimeException('CSV deve conter date,open,high,low,close,volume com separador vírgula.');
        }
        $records = [];
        while (($values = fgetcsv($file, escape: '')) !== false) {
            if ($values === [null]) {
                continue;
            }
            if (count($values) !== count($header)) {
                throw new RuntimeException('Linha do CSV com quantidade incorreta de colunas.');
            }
            $records[] = array_combine($header, $values);
        }
        return $records;
    } finally {
        fclose($file);
    }
}

function consolidate(array $records, string $before): array {
    $byDate = [];
    foreach ($records as $row) {
        $date = $row['date'] ?? '';
        if (!is_string($date) || !preg_match('/^(\d{4})-(\d{2})-(\d{2})$/D', $date, $parts)
            || !checkdate((int) $parts[2], (int) $parts[3], (int) $parts[1])) {
            throw new RuntimeException('Cada pregão deve ter data YYYY-MM-DD válida.');
        }
        if ($date >= $before) {
            continue;
        }
        if (isset($byDate[$date])) {
            throw new RuntimeException("Data duplicada: $date.");
        }
        $day = ['date' => $date];
        foreach (array_slice(FIELDS, 1) as $field) {
            $value = $row[$field] ?? null;
            if (!is_numeric($value) || !is_finite((float) $value)
                || ($field === 'volume' ? $value < 0 : $value <= 0)) {
                throw new RuntimeException("Valor inválido para $field em $date.");
            }
            $day[$field] = (float) $value;
        }
        if ($day['high'] < max($day['open'], $day['close']) || $day['low'] > min($day['open'], $day['close'])) {
            throw new RuntimeException("OHLC inconsistente em $date.");
        }
        $byDate[$date] = $day;
    }
    ksort($byDate);
    return array_values($byDate);
}

function makeFeatures(array $records): array {
    $features = [];
    for ($i = 1; $i < count($records); $i++) {
        $day = $records[$i];
        $yesterday = $records[$i - 1];
        $features[] = [
            log($day['close']) - log($yesterday['close']),
            log($day['open']) - log($yesterday['close']),
            log($day['close']) - log($day['open']),
            log($day['high']) - log($day['low']),
            log1p($day['volume']) - log1p($yesterday['volume']),
        ];
    }

    return $features;
}

function makeSamples(array $records, array $features): array {
    $samples = [];
    for ($i = LOOKBACK + 1; $i < count($records); $i++) {
        $previousClose = $records[$i - 1]['close'];
        $samples[] = [
            'date' => $records[$i]['date'],
            'input' => array_merge(...array_slice($features, $i - LOOKBACK - 1, LOOKBACK)),
            'previous_close' => $previousClose,
            'close' => $records[$i]['close'],
        ];
    }
    return $samples;
}

/** Fit one scale per column, using training data only. */
function fitScale(array $rows): array {
    $count = count($rows);
    $scale = [];
    foreach ($rows[0] as $column => $_) {
        $values = array_column($rows, $column);
        $mean = array_sum($values) / $count;
        $variance = array_sum(array_map(fn($value) => ($value - $mean) ** 2, $values)) / $count;
        $scale[] = [$mean, max(sqrt($variance), 1e-8)];
    }
    return $scale;
}

function normalize(array $row, array $scale): array {
    foreach ($row as $column => $value) {
        [$mean, $deviation] = $scale[$column];
        $row[$column] = ($value - $mean) / $deviation;
    }
    return $row;
}

function predictClose(NeuralNetwork $network, array $input, float $previousClose, array $inputScale, array $targetScale): float {
    [$mean, $deviation] = $targetScale[0];
    $normalizedReturn = $network->predict(normalize($input, $inputScale))[0];
    $prediction = $previousClose * exp($mean + $normalizedReturn * $deviation);
    if (!is_finite($prediction) || $prediction <= 0.0) {
        throw new RuntimeException('A rede retornou uma previsão de fechamento inválida.');
    }
    return $prediction;
}

function runForecast(): void {
    $options = getopt('', ['ticker:', 'csv:', 'forecast', 'help'], $argumentIndex);
    if (isset($options['help'])) {
        echo "Uso: php examples/09_stock_price_forecast.php [--ticker=PETR4] [--csv=historico.csv] [--forecast]\n";
        echo "Sem --forecast, avalia nos cinco últimos pregões. Com --forecast, prevê o próximo fechamento.\n";
        return;
    }
    if ($argumentIndex !== $_SERVER['argc'] || count(array_filter($options, 'is_array')) > 0) {
        throw new RuntimeException('Argumentos inválidos. Use --help.');
    }
    $ticker = strtoupper($options['ticker'] ?? 'PETR4');
    if (!preg_match('/^[A-Z0-9]{1,12}$/D', $ticker)) {
        throw new RuntimeException('Informe um ticker válido da B3.');
    }

    $csv = $options['csv'] ?? null;
    [$raw, $currency] = $csv === null ? loadBrapi($ticker) : [loadCsv($csv), ''];
    // The API can include an intraday candle. Use only dates before the local market day.
    $today = (new DateTimeImmutable('now', new DateTimeZone(MARKET_TIMEZONE)))->format('Y-m-d');
    $records = consolidate($raw, $today);
    $forecast = isset($options['forecast']);
    $holdout = $forecast ? 0 : HOLDOUT;
    $minimum = MIN_TRAIN_SAMPLES + LOOKBACK + 1 + $holdout;
    if (count($records) < $minimum) {
        throw new RuntimeException("São necessários pelo menos $minimum pregões anteriores ao dia corrente.");
    }

    $features = makeFeatures($records);
    $samples = makeSamples($records, $features);
    $train = array_slice($samples, 0, count($samples) - $holdout);
    $inputs = array_column($train, 'input');
    $targets = array_map(fn($row) => [log($row['close']) - log($row['previous_close'])], $train);
    $inputScale = fitScale($inputs);
    $targetScale = fitScale($targets);
    $random = new Random\Randomizer(new Random\Engine\Mt19937(42));
    $network = new NeuralNetwork([
        new Dense(count($inputs[0]), 12, 'tanh', random: $random),
        new Dense(12, 1, 'linear', random: $random),
    ]);
    $network->configure(['optimizer' => 'adam', 'learning_rate' => 0.001, 'batch_size' => 32, 'seed' => 42]);
    $network->train(
        array_map(fn($row) => normalize($row, $inputScale), $inputs),
        array_map(fn($row) => normalize($row, $targetScale), $targets),
        100
    );

    printf("Fonte: %s | Unidade: %s\n", $csv === null ? "brapi ($ticker)" : basename($csv), $currency ?: 'moeda do CSV');
    printf("Treino: %d amostras (%s a %s) | Janela: %d pregões",
        count($train), $train[0]['date'], $train[array_key_last($train)]['date'], LOOKBACK);

    if ($forecast) {
        $latest = $records[array_key_last($records)];
        $input = array_merge(...array_slice($features, -LOOKBACK));
        $prediction = predictClose($network, $input, $latest['close'], $inputScale, $targetScale);
        printf("\nÚltimo fechamento disponível (%s): %.2f\n", $latest['date'], $latest['close']);
        printf("Previsão para o pregão seguinte ao último registro: %.2f\n", $prediction);
        return;
    }

    printf(" | Teste: %d pregões\n", HOLDOUT);
    echo "Previsões de um passo à frente, sem retreinar no teste.\n\n";
    printf("%-10s %11s %11s %11s %11s\n", 'Data', 'Previsto', 'Real', 'Erro abs.', 'Anterior');

    $modelError = $baselineError = 0.0;
    foreach (array_slice($samples, -HOLDOUT) as $row) {
        $prediction = predictClose($network, $row['input'], $row['previous_close'], $inputScale, $targetScale);
        $error = abs($prediction - $row['close']);
        $modelError += $error;
        $baselineError += abs($row['previous_close'] - $row['close']);
        printf("%-10s %11.2f %11.2f %11.2f %11.2f\n", $row['date'], $prediction, $row['close'], $error, $row['previous_close']);
    }
    printf("\nMAE no teste — rede: %.4f | fechamento anterior: %.4f\n", $modelError / HOLDOUT, $baselineError / HOLDOUT);
}

try {
    runForecast();
} catch (Throwable $error) {
    fwrite(STDERR, $error->getMessage() . PHP_EOL);
    exit(1);
}
