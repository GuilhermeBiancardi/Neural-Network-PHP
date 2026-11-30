# Backends matriciais

O framework roda em PHP puro após `composer install`. Os backends opcionais são:

| Nome | Dispositivo | Operações |
| --- | --- | --- |
| `php` | CPU | Todas, em PHP puro |
| `tensor` | CPU | Multiplicação matricial, soma, subtração, transposição e produto elemento a elemento |
| `rindow` | CPU | Multiplicação matricial via Rindow |
| `opencl` | GPU | Multiplicação matricial via Rindow, OpenCL e CLBlast |

O modo automático seleciona Rindow CPU apenas quando há um serviço nativo disponível. O backend `rindow` pode ser selecionado manualmente para comparar a própria implementação PHP do Rindow.

As operações que não constam na coluna de um backend opcional são executadas em PHP. A disponibilidade depende da instalação e do runtime PHP que executa a aplicação.

## Rindow CPU e OpenCL GPU

Para CPU, instale o pacote na aplicação que consome esta biblioteca:

```bash
composer require rindow/rindow-math-matrix
```

Para GPU, instale também os drivers FFI do Rindow:

```bash
composer require rindow/rindow-math-matrix-matlibffi
```

O PHP precisa carregar FFI, e o sistema precisa de bibliotecas nativas compatíveis, incluindo OpenCL e CLBlast. Instale o driver OpenCL do fabricante da GPU, confira se o dispositivo aparece no diagnóstico local de OpenCL e siga o [guia de aceleração do Rindow](https://rindow.github.io/mathematics/acceleration/opencl.html) para as bibliotecas e os caminhos do seu sistema. O suporte depende da combinação de PHP, drivers, dispositivo e versões dos pacotes.

## Tensor CPU

Instale uma versão da extensão [Tensor](https://github.com/RubixML/Tensor) compilada para o seu PHP e habilite-a no arquivo de configuração usado pelo processo. Verifique com `php --ri tensor`.

## Seleção e diagnóstico

```php
use NeuralNetwork\Helper\Matrix;

Matrix::setVerbose(true);
print_r(Matrix::getBackendInfo());

Matrix::setPreferredBackend('php'); // Força o backend de referência.
Matrix::setPreferredBackend(null);  // Retoma a seleção automática.
```

`gpu_available` indica que um teste computacional em GPU passou. `gpu_enabled` indica que o backend selecionado é `opencl`. Escolher explicitamente um backend indisponível gera uma exceção. Se uma operação falhar durante a execução, o erro é propagado ao chamador.

```bash
php examples/test_gpu.php
php examples/benchmark_gpu.php
```

Compare tempos com os mesmos dados e tamanhos de matriz. No OpenCL, as transferências CPU–GPU fazem parte do tempo medido, e a multiplicação usa float32. Compare a precisão com tolerância e registre dispositivo, driver, versão do PHP e memória. A memória reportada pelo PHP mede a alocação do processo PHP, sem contabilizar a VRAM.
