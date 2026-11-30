# Neural Network PHP

Biblioteca para montar, treinar e executar redes neurais em **PHP 8.4 ou superior**. O treino e a inferência funcionam em PHP puro. Rindow e Tensor são backends matriciais opcionais.

## Instalação

Em um checkout do repositório:

```bash
composer install
composer test
php examples/01_basic_xor.php
```

Use `composer install --no-dev` para instalar sem o PHPUnit. Carregue `vendor/autoload.php` na aplicação. A inclusão direta de `NeuralNetwork.class.php` continua disponível para integrações existentes.

## Classificação com treino reproduzível

```php
<?php
require __DIR__ . '/vendor/autoload.php';

use NeuralNetwork\Layer\Dense;
use Random\Engine\Mt19937;
use Random\Randomizer;

$initialization = new Randomizer(new Mt19937(42));
$model = new NeuralNetwork([
    new Dense(2, 8, 'tanh', random: $initialization),
    new Dense(8, 2, 'softmax', random: $initialization),
]);

$model->configure([
    'optimizer' => 'adam',
    'learning_rate' => 0.03,
    'loss' => 'crossentropy',
    'batch_size' => 4,
    'seed' => 42,
]);

$inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];
$targets = [[1, 0], [0, 1], [0, 1], [1, 0]];
$history = $model->train($inputs, $targets, 500);

$probabilities = $model->predict([0, 1]);
$model->save(__DIR__ . '/xor.json');
$loaded = NeuralNetwork::load(__DIR__ . '/xor.json');
```

O gerador passado às camadas controla a inicialização. A opção `seed` controla a ordem dos lotes e o Dropout durante o treino. Use ambos para repetir uma execução com os mesmos dados e backend. `predict()` aceita um vetor ou um lote de vetores. Para convoluções, forneça sempre um lote `[batch, canais, altura, largura]`, mesmo com uma única imagem.

## Treinamento

`train($inputs, $targets, $epochs, $patience = 0, $verbose = false, $validationData = null)` retorna uma lista com `epoch`, `loss` e `validation_loss` por época. A perda da época pondera os lotes pelo número de amostras. Dados irregulares, valores não finitos, incompatibilidades de dimensões e parâmetros inválidos geram exceções.

```php
$history = $model->train(
    $trainInputs,
    $trainTargets,
    epochs: 500,
    patience: 20,
    validationData: ['inputs' => $validationInputs, 'targets' => $validationTargets],
);
```

Com `patience > 0`, o treino restaura os parâmetros, o estado do otimizador e a época do melhor resultado observado. Com dados de validação, a métrica monitorada é a perda de validação. Sem esses dados, é a perda de treino. O histórico inclui as épocas executadas até a parada, inclusive as posteriores à restauração.

| Opção | Comportamento |
| --- | --- |
| `optimizer` | `sgd`, `adam`, `adamw` ou `rmsprop`. Alterar opções do otimizador reinicia seu estado. |
| `learning_rate` | Taxa positiva de aprendizado. |
| `momentum` | Aceito pelo SGD. |
| `weight_decay` | Aceito por SGD e AdamW. O AdamW aplica decaimento desacoplado aos pesos. |
| `gradient_clip` | Clipping por valor em SGD, Adam e AdamW. Zero desativa. |
| `loss` | `mse` ou `crossentropy`. |
| `batch_size` | Inteiro positivo, com padrão 32. |
| `seed` | Inteiro para reprodução do treino ou `null` para usar a aleatoriedade padrão do PHP. |

O MSE calcula a média sobre amostras e saídas. Para regressão, use normalmente uma saída `linear`. A entropia cruzada categórica usa os logits da última camada Dense e aceita alvos one-hot ou distribuições que somem 1. A última Dense pode usar `softmax` para retornar probabilidades ou `linear` para retornar logits em `predict()`. Em código que usa `CrossEntropy` diretamente, passe `fromLogits: true` para entradas em logits.

## Camadas e ativações

- `Dense($inputSize, $outputSize, $activation, $init = 'xavier', $random = null)` aceita uma ativação por nome ou um objeto que implemente `ActivationInterface`. As ativações disponíveis são sigmoid, relu, leaky-relu, elu, tanh, softmax, linear, gelu, hardsigmoid, hardswish e hardtanh.
- `Conv2D($inChannels, $outChannels, $kernelSize, $stride = 1, $padding = 0, $random = null)` aplica a convolução aos planos de entrada.
- `Flatten` preserva a dimensão do lote e transforma cada amostra em um vetor.
- `BatchNormalization($numFeatures, $momentum = 0.9)` opera em vetores e usa as estatísticas acumuladas na inferência.
- `Dropout($rate)` aplica uma máscara durante o treino. Aceita taxas de zero, inclusive, até um, exclusivo.

Uma rede convolucional simples termina com uma Dense de classificação:

```php
use NeuralNetwork\Layer\{Conv2D, Dense, Flatten};

$model = new NeuralNetwork([
    new Conv2D(1, 4, 3, padding: 1),
    new Flatten(),
    new Dense(4 * 8 * 8, 3, 'softmax'),
]);
$model->configure(['optimizer' => 'adam', 'loss' => 'crossentropy']);
// Entrada de treino/inferência: [batch, 1, 8, 8].
```

## Checkpoints

`save($path)` grava um JSON versionado com arquitetura, parâmetros, opções das ativações, perda, configuração de treino e estado do otimizador. A gravação usa um arquivo temporário no mesmo diretório e renomeação após a escrita. `NeuralNetwork::load($path)` valida os dados e reconstrói apenas os componentes integrados. O limite do formato é 128 MiB. Camadas personalizadas continuam disponíveis em memória.

Arquivos antigos produzidos com a serialização do PHP precisam ser reexportados por um processo de migração em ambiente confiável. O carregador atual aceita o formato JSON versionado. Como a normalização dos gradientes e as atualizações de Adam e AdamW foram corrigidas, treinos novos podem produzir resultados diferentes com os mesmos hiperparâmetros do código anterior.

## Backends e benchmarks

O modo automático tenta OpenCL GPU, Tensor CPU, Rindow CPU com biblioteca nativa e PHP puro. A GPU só é reportada após a inicialização de um dispositivo GPU e uma multiplicação de teste bem-sucedida. No backend OpenCL, a multiplicação usa float32 e inclui transferências de memória; as demais operações continuam no PHP. Veja [GPU_SETUP.md](GPU_SETUP.md) para instalação e diagnóstico.

```bash
php examples/test_gpu.php
composer benchmark
```

## Exemplos

Os scripts em [examples](examples/) cobrem XOR, regressão seno, classificação multiclasse, comparação de otimizadores, persistência, BatchNormalization com Dropout, regressão multivariada e ativações. A CI executa esses exemplos e os diagnósticos de backend em PHP 8.4, 8.5 e 8.6. O benchmark completo pode ser executado separadamente na máquina onde o modelo será usado.
