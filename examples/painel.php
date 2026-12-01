<?php
declare(strict_types=1);

// Run with: php -S 127.0.0.1:8080 -t examples examples/painel.php
const EXAMPLES = [
    1 => '01_basic_xor.php', 2 => '02_regression_sin.php', 3 => '03_multiclass_classification.php',
    4 => '04_optimizers_comparison.php', 5 => '05_save_load.php', 6 => '06_advanced_configuration.php',
    7 => '07_multivariate_regression.php', 8 => '08_test_activations_functions.php',
    9 => '09_stock_price_forecast.php', 10 => '10_next_token_embedding.php', 11 => '11_fashion_mnist.php',
    12 => '12_reinforcement_gridworld.php',
];

function abortRequest(int $status, string $message): never {
    http_response_code($status);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode(['message' => $message], JSON_UNESCAPED_UNICODE);
    exit;
}

$host = $_SERVER['HTTP_HOST'] ?? '';
if (PHP_SAPI !== 'cli-server' || !in_array($_SERVER['REMOTE_ADDR'] ?? '', ['127.0.0.1', '::1'], true)
    || !preg_match('/^(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?$/D', $host)) {
    abortRequest(403, 'O painel só aceita acesso local pelo servidor PHP.');
}

$path = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);
$method = $_SERVER['REQUEST_METHOD'];
header('X-Content-Type-Options: nosniff');
header("Content-Security-Policy: default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'");
if ($method === 'GET' && in_array($path, ['/', '/painel.html', '/painel.css', '/painel.js'], true)) {
    $file = $path === '/' ? 'painel.html' : substr($path, 1);
    header('Content-Type: ' . match ($file) {
        'painel.css' => 'text/css',
        'painel.js' => 'text/javascript',
        default => 'text/html',
    } . '; charset=utf-8');
    readfile(__DIR__ . '/' . $file);
    exit;
}
if ($path !== '/executar') {
    abortRequest(404, 'Página inexistente.');
}
if ($method !== 'POST' || ($_SERVER['HTTP_X_REQUESTED_WITH'] ?? '') !== 'ExamplesPanel'
    || !in_array($_SERVER['HTTP_ORIGIN'] ?? '', ['', "http://$host"], true)) {
    abortRequest(403, 'A execução deve partir do painel local.');
}

$body = file_get_contents('php://input', length: 600001);
if ($body === false || strlen($body) > 600000) {
    abortRequest(413, 'O CSV excede o limite aceito pelo painel.');
}
$data = json_decode($body, true);
$id = $data['id'] ?? null;
$options = $data['options'] ?? [];
if (!is_int($id) || !isset(EXAMPLES[$id]) || !is_array($options)) {
    abortRequest(400, 'Exemplo inválido.');
}

$command = [PHP_BINARY, '-d', 'display_errors=stderr', __DIR__ . '/' . EXAMPLES[$id]];
$temporaryCsv = null;
if ($id === 2) {
    $activation = $options['activation'] ?? 'tanh';
    if (!in_array($activation, ['tanh', 'softsign'], true)) {
        abortRequest(400, 'Ativação inválida.');
    }
    $command[] = "--activation=$activation";
} elseif ($id === 9) {
    $ticker = $options['ticker'] ?? 'PETR4';
    $forecast = $options['forecast'] ?? false;
    $csv = $options['csv'] ?? '';
    if (!is_string($ticker) || !preg_match('/^[A-Z0-9]{1,12}$/D', $ticker)
        || !is_bool($forecast) || !is_string($csv) || strlen($csv) > 512000) {
        abortRequest(400, 'Ticker, modo ou CSV inválido.');
    }
    $command[] = '--ticker=' . $ticker;
    if ($forecast) {
        $command[] = '--forecast';
    }
    if ($csv !== '') {
        $temporaryCsv = tempnam(sys_get_temp_dir(), 'nn-stock-');
        if ($temporaryCsv === false) {
            abortRequest(500, 'Não foi possível receber o CSV.');
        }
        register_shutdown_function(static fn() => @unlink($temporaryCsv));
        if (file_put_contents($temporaryCsv, $csv) !== strlen($csv)) {
            abortRequest(500, 'Não foi possível gravar o CSV.');
        }
        $command[] = '--csv=' . $temporaryCsv;
    }
} elseif ($id === 10) {
    $prompt = $options['prompt'] ?? 'o gato dormiu';
    $optimizer = $options['optimizer'] ?? 'adam';
    if (!in_array($optimizer, ['adam', 'adagrad'], true)) {
        abortRequest(400, 'Otimizador inválido.');
    }
    if (!is_string($prompt) || strlen($prompt) > 300) {
        abortRequest(400, 'O contexto precisa ter no máximo 300 bytes.');
    }
    array_push($command, "--optimizer=$optimizer", '--', $prompt);
} elseif ($id === 11) {
    foreach (['train-limit' => [1200, 5000], 'test-limit' => [400, 1000], 'epochs' => [5, 10], 'hidden' => [24, 64], 'preview-every' => [1, 10]] as $name => [$default, $max]) {
        $value = $options[$name] ?? $default;
        if (!is_int($value) || $value < 1 || $value > $max) {
            abortRequest(400, "Valor inválido para $name.");
        }
        $command[] = "--$name=$value";
    }
    $activation = $options['activation'] ?? 'relu';
    if (!in_array($activation, ['relu', 'silu', 'prelu', 'mish', 'softsign'], true)) {
        abortRequest(400, 'Ativação inválida.');
    }
    $optimizer = $options['optimizer'] ?? 'adam';
    $schedule = $options['schedule'] ?? 'fixed';
    $validationLimit = $options['validation-limit'] ?? 0;
    if (!in_array($optimizer, ['adam', 'nadam', 'radam'], true)
        || !in_array($schedule, ['fixed', 'plateau'], true)
        || !is_int($validationLimit) || $validationLimit < 0 || $validationLimit > 1000) {
        abortRequest(400, 'Otimizador, modo de taxa ou amostra de validação inválida.');
    }
    array_push($command, "--activation=$activation", "--optimizer=$optimizer", '--preview');
    if ($schedule === 'plateau') {
        $command[] = '--plateau';
    }
    if ($validationLimit > 0) {
        $command[] = "--validation-limit=$validationLimit";
    }
} elseif ($id === 12) {
    $episodes = $options['episodes'] ?? 400;
    $seed = $options['seed'] ?? 42;
    $interval = $options['preview-every'] ?? 10;
    if (!is_int($interval) || $interval < 1 || $interval > 800) {
        abortRequest(400, 'Intervalo de atualização inválido.');
    }
    if (!is_int($episodes) || $episodes < 1 || $episodes > 800
        || !is_int($seed) || $seed < 0 || $seed > 2147483647) {
        abortRequest(400, 'Quantidade de episódios ou semente inválida.');
    }
    array_push($command, "--episodes=$episodes", "--seed=$seed", "--preview-every=$interval", '--json');
}

if (!function_exists('proc_open')) {
    abortRequest(500, 'Habilite proc_open no PHP para executar exemplos pelo painel.');
}
$process = @proc_open($command, [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['redirect', 1]], $pipes, __DIR__);
if (!is_resource($process)) {
    abortRequest(500, 'Não foi possível iniciar o exemplo.');
}

fclose($pipes[0]);
stream_set_blocking($pipes[1], false);
ignore_user_abort(true);
set_time_limit(0);
header('Content-Type: application/x-ndjson; charset=utf-8');
header('Cache-Control: no-store');
header('X-Accel-Buffering: no');
while (ob_get_level() > 0) {
    ob_end_flush();
}

function sendEvent(array $event): void {
    echo json_encode($event, JSON_INVALID_UTF8_SUBSTITUTE | JSON_UNESCAPED_UNICODE) . "\n";
    flush();
}

$start = hrtime(true);
$lastHeartbeat = $start;
$pending = '';
$bytes = 0;
$error = null;
sendEvent(['type' => 'start']);
try {
    while (!feof($pipes[1])) {
        $now = hrtime(true);
        if ($now - $start > 300_000_000_000 || $bytes > 2_000_000) {
            $error = 'A execução atingiu o limite de tempo ou de saída do painel.';
            break;
        }
        if ($now - $lastHeartbeat >= 1_000_000_000) {
            sendEvent(['type' => 'heartbeat', 'seconds' => ($now - $start) / 1e9]);
            $lastHeartbeat = $now;
        }
        if (connection_aborted()) {
            break;
        }
        $read = [$pipes[1]];
        $write = $except = null;
        if (stream_select($read, $write, $except, 0, 250000) === false) {
            $error = 'Falha ao ler a saída do processo.';
            break;
        }
        $chunk = fread($pipes[1], 16384);
        if ($chunk === false) {
            $error = 'Falha ao ler a saída do processo.';
            break;
        }
        $bytes += strlen($chunk);
        $pending .= $chunk;
        $lines = explode("\n", $pending);
        $pending = array_pop($lines);
        if ($lines !== []) {
            sendEvent(['type' => 'lines', 'lines' => $lines]);
        }
    }
} finally {
    if ($error !== null || connection_aborted()) {
        proc_terminate($process);
    }
    fclose($pipes[1]);
    $code = proc_close($process);
}

if (!connection_aborted()) {
    if ($pending !== '') {
        sendEvent(['type' => 'lines', 'lines' => [$pending]]);
    }
    sendEvent(['type' => 'end', 'code' => $code, 'message' => $error, 'seconds' => (hrtime(true) - $start) / 1e9]);
}
