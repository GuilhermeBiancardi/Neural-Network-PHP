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
| `optimizer` | `sgd`, `nesterov`, `adam`, `adamw`, `rmsprop`, `adagrad`, `nadam` ou `radam`. Alterar opções do otimizador reinicia seu estado. |
| `learning_rate` | Taxa positiva de aprendizado. |
| `momentum` | Aceito pelo SGD e Nesterov. Nesterov usa 0,9 por padrão e requer um valor entre 0 e 1, sem incluir os limites. |
| `weight_decay` | Aceito por SGD, Nesterov e AdamW. O AdamW aplica decaimento desacoplado aos pesos. |
| `gradient_clip` | Clipping por valor em SGD, Nesterov, Adam, AdamW, Nadam e RAdam. Zero desativa. |
| `loss` | `mse` ou `crossentropy`. |
| `batch_size` | Inteiro positivo, com padrão 32. |
| `seed` | Inteiro para reprodução do treino ou `null` para usar a aleatoriedade padrão do PHP. |
| `scheduler` | Instância de `ReduceLROnPlateau` ou `null`. Quando habilitado, exige `validationData` no treino. |

O MSE calcula a média sobre amostras e saídas. Para regressão, use normalmente uma saída `linear`. A entropia cruzada categórica usa os logits da última camada Dense e aceita alvos one-hot ou distribuições que somem 1. A última Dense pode usar `softmax` para retornar probabilidades ou `linear` para retornar logits em `predict()`. Em código que usa `CrossEntropy` diretamente, passe `fromLogits: true` para entradas em logits.

## Camadas e ativações

- `Dense($inputSize, $outputSize, $activation, $init = 'xavier', $random = null)` aceita uma ativação por nome ou um objeto que implemente `ActivationInterface`. As ativações disponíveis são sigmoid, relu, leaky-relu, elu, tanh, softmax, linear, gelu, hardsigmoid, hardswish, hardtanh, silu (também chamada swish), softplus, prelu, mish e softsign.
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

### Previsão do fechamento de uma ação

O [exemplo 09](examples/09_stock_price_forecast.php) consulta cerca de um ano de cotações diárias públicas de **PETR4** na [brapi](https://brapi.dev/docs/acoes/historico), por padrão. É possível indicar outro ticker da B3. Se o ticker exigir autenticação, defina `BRAPI_TOKEN` no ambiente.

```bash
php examples/09_stock_price_forecast.php
php examples/09_stock_price_forecast.php --ticker=VALE3
php examples/09_stock_price_forecast.php --csv=/caminho/historico.csv
```

O CSV deve ter as colunas `date,open,high,low,close,volume`, com vírgula como separador, datas `YYYY-MM-DD` e preços com ponto decimal. A ordem das linhas pode ser crescente ou decrescente. O script descarta registros do dia corrente no horário de São Paulo para evitar usar uma cotação intradiária, mesmo quando uma barra já aparece no provedor.

O modelo estima o retorno do próximo pregão a partir dos cinco anteriores, usando abertura, máxima, mínima, fechamento e volume. O treino e a normalização usam apenas dados anteriores às cinco datas reservadas. No teste, o modelo fica fixo e prevê um pregão por vez. Depois que o fechamento de um pregão reservado é conhecido, ele pode compor a entrada da previsão seguinte, sem entrar no treino. A tabela compara a estimativa com o fechamento real e mostra o erro absoluto. O MAE da rede é comparado ao de repetir o último fechamento. A avaliação usa apenas cinco pregões. O fechamento da série histórica pode ser ajustado pelo provedor. A CI verifica o modo CSV sem consultar a API.

Para treinar com todo o histórico consolidado e prever o próximo fechamento, use `--forecast`:

```bash
php examples/09_stock_price_forecast.php --forecast
php examples/09_stock_price_forecast.php --forecast --csv=/caminho/historico.csv
```

Nesse modo, as cinco datas reservadas no modo de avaliação também entram no treino. A saída mostra a data e o preço do último fechamento disponível e estima o fechamento do pregão seguinte a esse registro. O modo de previsão não calcula MAE, pois ainda não há um valor observado para a data estimada.

### Previsão do próximo token com embeddings

O [exemplo 10](examples/10_next_token_embedding.php) divide um texto curto em palavras e pontuação, associa cada token a um ID e usa os três tokens anteriores para prever o seguinte. O script treina a tabela de embeddings junto com as camadas Dense, mostra um vetor antes e depois do treino e gera uma continuação escolhendo o token mais provável a cada passo.

```bash
php examples/10_next_token_embedding.php
php examples/10_next_token_embedding.php 'o volume do'
php examples/10_next_token_embedding.php --optimizer=adagrad 'o volume do'
```

O vocabulário vem das frases do próprio exemplo e diferencia maiúsculas de minúsculas. A rede usa uma janela fixa e camadas densas. O corpus pequeno permite observar como os pares de treino e os embeddings funcionam. As probabilidades exibidas refletem o ajuste a esse corpus.

### Classificação de imagens com Fashion MNIST

O [exemplo 11](examples/11_fashion_mnist.php) adapta o [tutorial de classificação do TensorFlow](https://www.tensorflow.org/tutorials/keras/classification?hl=pt-br) para o framework em PHP. Ele baixa os arquivos oficiais do [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist), normaliza os pixels das imagens de 28 × 28 para o intervalo de 0 a 1 e treina uma rede `Flatten → Dense (ReLU) → Dense (Softmax)` para classificar dez tipos de roupa.

```bash
php examples/11_fashion_mnist.php
php examples/11_fashion_mnist.php --activation=silu
php examples/11_fashion_mnist.php --activation=prelu
php examples/11_fashion_mnist.php --train-limit=5000 --test-limit=1000 --epochs=10 --hidden=64
```

A primeira execução baixa cerca de 31 MB e guarda os quatro arquivos em `examples/data/fashion-mnist/`. As seguintes reaproveitam os arquivos verificados. Use `--data-dir=/caminho/para/fashion-mnist` para apontar para os arquivos oficiais já baixados. É necessário ter a extensão PHP `zlib`.

Por padrão, o exemplo treina com as primeiras 1.200 imagens da divisão oficial de treino por cinco épocas e avalia nas primeiras 400 da divisão oficial de teste. A saída mostra a perda por época, o tempo de treino, a acurácia total, os acertos por classe e algumas previsões. O campo **Ativação** no painel equivale a `--activation`. ReLU, SiLU e PReLU usam a mesma inicialização e semente para facilitar a comparação. Aumentar `--train-limit` e `--hidden` aumenta o custo do treino. As imagens de treino ficam em memória.

### Painel local dos exemplos

Na raiz do repositório, inicie o servidor de desenvolvimento:

```bash
php -S 127.0.0.1:8080 -t examples examples/painel.php
```

Abra [o painel](http://127.0.0.1:8080/painel.html) e escolha um dos 12 exemplos. O painel chama os scripts PHP do projeto e mostra os gráficos, as tabelas e a saída do terminal. Os controles permitem escolher o modo e o ticker da previsão de ações ou fornecer um CSV local, mudar o contexto dos embeddings e ajustar a quantidade de imagens e épocas do Fashion MNIST. O exemplo de imagens mostra miniaturas do conjunto de teste e reutiliza o cache do script de terminal.

Use o servidor local para executar os exemplos pelo navegador. Em uma aba aberta diretamente como arquivo, o HTML mostra o comando de inicialização. Os scripts também podem ser rodados individualmente pelo terminal.


### Aprendizado por reforço em um labirinto

O [exemplo 12](examples/12_reinforcement_gridworld.php) usa uma rede densa para estimar o valor de quatro ações. O agente DQN explora um mapa fixo de 10 × 10, guarda transições e atualiza suas estimativas com uma rede-alvo. O treino usa 400 episódios por padrão, alternando a entrada com outros pontos de partida para que a rede aprenda caminhos de diferentes comprimentos. Cada tentativa termina ao alcançar a saída ou ao atingir 80 passos. Chegar à saída rende recompensa positiva, enquanto passos e colisões rendem penalidades. Na avaliação, o agente treinado escolhe a ação de maior valor e é comparado com uma política aleatória a partir dos mesmos pontos de partida.

```bash
php examples/12_reinforcement_gridworld.php
php examples/12_reinforcement_gridworld.php --episodes=600 --seed=7
```

No painel, o exemplo mostra as curvas de recompensa e passos, a comparação das duas políticas e a reprodução do percurso a partir da entrada. A avaliação usa o mesmo mapa do treinamento.

No painel, **Atualizar a cada** controla a frequência das prévias. O labirinto mostra a política sem exploração a cada 10 episódios por padrão e atualiza as curvas de recompensa e passos. O Fashion MNIST mostra, por padrão, as previsões nas mesmas oito imagens de treino a cada época. As imagens e a acurácia do conjunto oficial de teste aparecem depois do treino.

O [exemplo 04](examples/04_optimizers_comparison.php) inclui Adagrad, que acumula os quadrados dos gradientes para ajustar a taxa de aprendizado de cada parâmetro. O [exemplo 06](examples/06_advanced_configuration.php) usa Softplus na saída para manter as estimativas positivas. A PReLU aprende uma inclinação para cada neurônio da camada Dense. As inclinações ficam no checkpoint e seguem o tratamento dos biases em relação ao decaimento de pesos.


### Novas ativações, otimizadores e taxa adaptativa

O exemplo 02 compara `tanh` e Softsign com a mesma inicialização. O exemplo 04 inclui Nadam e RAdam na comparação de otimizadores, e o exemplo 08 mostra a saída e a derivada de Mish e Softsign.

```bash
php examples/02_regression_sin.php --activation=softsign
php examples/04_optimizers_comparison.php
php examples/11_fashion_mnist.php --activation=mish --optimizer=radam --validation-limit=200
php examples/11_fashion_mnist.php --activation=mish --optimizer=radam --validation-limit=200 --plateau
```

As duas últimas execuções usam as mesmas imagens para treino e validação. A última habilita a redução de taxa. O Fashion MNIST retira a amostra de validação da divisão oficial de treino, depois das imagens escolhidas para ajustar os pesos. A divisão oficial de teste permanece reservada para a avaliação final. No painel, é possível acompanhar as perdas e a taxa usada a cada época quando o agendador está ativo.

Em um modelo próprio, configure o agendador e passe `validationData` em cada chamada a `train()`:

```php
use NeuralNetwork\Scheduler\ReduceLROnPlateau;

$model->configure([
    'optimizer' => 'nadam',
    'scheduler' => new ReduceLROnPlateau(factor: 0.5, patience: 2, minLearningRate: 1e-6),
]);
```

Neste exemplo, o agendador tolera duas épocas consecutivas sem melhora significativa da perda de validação e reduz a taxa pela metade na terceira. O histórico registra `learning_rate` usada na época e `next_learning_rate` para a próxima. A redução preserva o estado do otimizador. O checkpoint preserva a taxa atual, a melhor perda observada e o contador do agendador.
