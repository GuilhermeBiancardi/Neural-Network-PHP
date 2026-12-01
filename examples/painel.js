'use strict';

const catalog = [
  ['XOR', 'Classificação', 'Aprenda a separar as quatro combinações binárias com uma rede pequena.', 'Probabilidade prevista para cada entrada.', '01_basic_xor.php'],
  ['Regressão seno', 'Regressão', 'Compare a aproximação aprendida pela rede com a função seno.', 'Previsões, valores reais e perda do treinamento.', '02_regression_sin.php'],
  ['Classificação multiclasse', 'Classificação', 'Observe como a rede distribui probabilidades entre três classes.', 'Distribuição de probabilidades nas amostras do exemplo.', '03_multiclass_classification.php'],
  ['Comparação de otimizadores', 'Treinamento', 'Compare otimizadores usando a mesma inicialização, incluindo Nadam e RAdam.', 'Perda por época e erro final de cada otimizador.', '04_optimizers_comparison.php'],
  ['Salvar e carregar', 'Persistência', 'Treine o XOR, grave o checkpoint e execute a predição com o modelo recarregado.', 'Probabilidades após reabrir o checkpoint.', '05_save_load.php'],
  ['Normalização e Dropout', 'Treinamento', 'Veja o resultado de uma rede com BatchNormalization e Dropout em uma regressão.', 'Previsão comparada com o valor calculado pela função.', '06_advanced_configuration.php'],
  ['Regressão multivariada', 'Regressão', 'Use cinco variáveis de entrada para estimar um valor contínuo.', 'Valores previstos e reais nas amostras exibidas pelo script.', '07_multivariate_regression.php'],
  ['Funções de ativação', 'Fundamentos', 'Compare as respostas e derivadas das ativações avaliadas pelo exemplo.', 'Selecione uma função para explorar os valores.', '08_test_activations_functions.php'],
  ['Previsão de ações', 'Série temporal', 'Avalie cinco fechamentos ou treine com todo o histórico para estimar o próximo pregão.', 'Fechamentos reais, previstos e referência do pregão anterior.', '09_stock_price_forecast.php'],
  ['Embeddings e texto', 'Linguagem', 'Treine uma tabela de embeddings para completar um texto curto, token por token.', 'Vetor antes e depois do treino e próximos tokens mais prováveis.', '10_next_token_embedding.php'],
  ['Fashion MNIST', 'Visão computacional', 'Classifique imagens de roupas em dez categorias e visualize os acertos.', 'Acurácia por classe e imagens reais do conjunto de teste.', '11_fashion_mnist.php'],
  ['Labirinto por recompensa', 'Aprendizado por reforço', 'Treine um agente em um labirinto 10×10 e compare suas decisões com movimentos aleatórios.', 'Percurso aprendido, chegadas à saída e recompensa por episódio.', '12_reinforcement_gridworld.php'],
];

const get = id => document.getElementById(id);
const palette = ['#19785e', '#6557a6', '#b15b22', '#a63e66', '#375d98', '#796522', '#36727c', '#8b543d'];
const digits = '[+-]?(?:\\d*\\.)?\\d+(?:[eE][+-]?\\d+)?';
const format = (number, maximumFractionDigits = 4) => new Intl.NumberFormat('pt-BR', { maximumFractionDigits }).format(number);
let selected = 1;
let running = null;
const runs = new Map();

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function buildMenu() {
  const menu = get('examples');
  catalog.forEach(([name], index) => {
    const category = {0: 'Fundamentos', 5: 'Redes e dados', 8: 'Aplicações'}[index];
    if (category) menu.append(element('p', category, 'nav-group'));
    const button = element('button', undefined, 'nav-button');
    button.type = 'button';
    button.dataset.example = index + 1;
    button.append(element('span', String(index + 1).padStart(2, '0'), 'number'), element('span', name));
    button.addEventListener('click', () => selectExample(index + 1));
    menu.append(button);
  });
}

function field(label, name, attributes, choices) {
  const wrapper = element('label', label, 'field');
  const input = element(choices ? 'select' : 'input');
  input.name = name;
  for (const [key, value] of Object.entries(attributes ?? {})) input[key] = value;
  if (choices) {
    for (const [value, caption] of choices) {
      const option = element('option', caption);
      option.value = value;
      input.append(option);
    }
  }
  wrapper.append(input);
  get('settings').append(wrapper);
}

function selectExample(id) {
  selected = id;
  const [name, category, description, chart, filename] = catalog[id - 1];
  get('example-title').textContent = name;
  get('breadcrumb').textContent = name;
  get('category').textContent = category;
  get('filename').textContent = filename;
  get('description').textContent = description;
  get('chart-description').textContent = chart;
  for (const button of get('examples').querySelectorAll('button')) {
    button.setAttribute('aria-current', String(Number(button.dataset.example) === id));
  }
  get('settings').replaceChildren();
  if (id === 2) field('Ativação', 'activation', {}, [['tanh', 'Tanh'], ['softsign', 'Softsign']]);
  if (id === 9) {
    field('Ticker', 'ticker', {type: 'text', value: 'PETR4', required: true, maxLength: 12, pattern: '[A-Za-z0-9]+'});
    field('Modo', 'mode', {}, [['test', 'Avaliar 5 pregões'], ['forecast', 'Prever próximo pregão']]);
    field('CSV opcional', 'csv', {type: 'file', accept: '.csv,text/csv'});
  }
  if (id === 10) {
    field('Contexto', 'prompt', {type: 'text', value: 'o gato dormiu', required: true, maxLength: 150});
    field('Otimizador', 'optimizer', {}, [['adam', 'Adam'], ['adagrad', 'Adagrad']]);
  }
  if (id === 11) {
    for (const [label, key, value, max] of [
      ['Treino', 'train-limit', 1200, 5000], ['Teste', 'test-limit', 400, 1000], ['Épocas', 'epochs', 5, 10], ['Neurônios', 'hidden', 24, 64], ['Atualizar a cada (épocas)', 'preview-every', 1, 10],
    ]) field(label, key, {type: 'number', required: true, min: 1, max, value});
    field('Ativação', 'activation', {}, [['relu', 'ReLU'], ['silu', 'SiLU'], ['prelu', 'PReLU'], ['mish', 'Mish'], ['softsign', 'Softsign']]);
    field('Otimizador', 'optimizer', {}, [['adam', 'Adam'], ['nadam', 'Nadam'], ['radam', 'RAdam']]);
    field('Taxa de aprendizado', 'schedule', {}, [['fixed', 'Fixa'], ['plateau', 'Reduzir no platô']]);
    field('Imagens de validação (0 = automático)', 'validation-limit', {type: 'number', required: true, min: 0, max: 1000, value: 0});
  }
  if (id === 12) {
    field('Episódios', 'episodes', {type: 'number', required: true, min: 1, max: 800, value: 400});
    field('Semente', 'seed', {type: 'number', required: true, min: 0, max: 2147483647, value: 42});
    field('Atualizar a cada (episódios)', 'preview-every', {type: 'number', required: true, min: 1, max: 800, value: 10});
  }
  showRun();
}

function section(container, title) {
  const box = element('section');
  box.append(element('h3', title));
  container.append(box);
  return box;
}

function table(container, title, headers, rows) {
  if (!rows.length) return;
  const box = section(container, title);
  const wrapper = element('div', undefined, 'table-wrap');
  const grid = element('table');
  const header = grid.createTHead().insertRow();
  headers.forEach(label => {
    const cell = element('th', label);
    cell.scope = 'col';
    header.append(cell);
  });
  const body = grid.createTBody();
  rows.forEach(row => {
    const entry = body.insertRow();
    row.forEach(value => entry.insertCell().textContent = value);
  });
  wrapper.append(grid);
  box.append(wrapper);
}

function bars(container, title, items, maximum, label = value => format(value)) {
  if (!items.length) return;
  const box = section(container, title);
  items.forEach(([name, value, caption]) => {
    const row = element('div', undefined, 'bar-row');
    const track = element('div', undefined, 'track');
    const fill = element('span');
    fill.style.width = Math.max(0, Math.min(100, 100 * value / (maximum || 1))) + '%';
    track.append(fill);
    row.append(element('span', name), track, element('strong', caption ?? label(value)));
    box.append(row);
  });
}

function chart(container, title, series, axisLabel) {
  series = series.filter(seriesItem => seriesItem.values.length);
  if (!series.length) return;
  const box = section(container, title);
  const canvas = element('canvas', undefined, 'chart');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', title + '. ' + series.map(item =>
    item.name + ': primeiro ' + format(item.values[0]) + ', último ' + format(item.values.at(-1))).join('. '));
  box.append(canvas);
  const legend = element('div', undefined, 'legend');
  series.forEach((item, i) => {
    const label = element('span');
    const dot = element('i');
    dot.style.backgroundColor = palette[i % palette.length];
    label.append(dot, document.createTextNode(item.name));
    legend.append(label);
  });
  box.append(legend);

  const draw = () => {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const context = canvas.getContext('2d');
    context.scale(dpr, dpr);
    const values = series.flatMap(item => item.values);
    let min = Math.min(...values), max = Math.max(...values);
    const padding = (max - min || Math.abs(max) || 1) * .08;
    min -= padding;
    max += padding;
    const left = 58, right = width - 14, top = 13, bottom = height - 30;
    context.font = '12px system-ui';
    context.fillStyle = '#53625a';
    context.strokeStyle = '#e3eae3';
    for (let tick = 0; tick <= 4; tick++) {
      const y = bottom - (bottom - top) * tick / 4;
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillText(format(min + (max - min) * tick / 4, 3), 2, y + 4);
    }
    context.fillText('1', left, height - 8);
    const last = String(Math.max(...series.map(item => item.values.length)));
    context.fillText(last, right - context.measureText(last).width, height - 8);
    context.fillText(axisLabel, (left + right - context.measureText(axisLabel).width) / 2, height - 8);
    series.forEach((item, index) => {
      context.strokeStyle = context.fillStyle = palette[index % palette.length];
      context.lineWidth = 2;
      context.beginPath();
      item.values.forEach((value, i) => {
        const x = left + (right - left) * i / Math.max(1, item.values.length - 1);
        const y = bottom - (bottom - top) * (value - min) / (max - min);
        if (i === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.stroke();
      if (item.values.length === 1) {
        context.beginPath();
        context.arc(left, bottom - (bottom - top) * (item.values[0] - min) / (max - min), 3, 0, 2 * Math.PI);
        context.fill();
      }
    });
  };
  draw();
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  chartObservers.push(observer);
}

let chartObservers = [];

function showImages(container, images, title = 'Imagens do conjunto de teste') {
  if (!images.length) return;
  const box = section(container, title);
  const grid = element('div', undefined, 'image-grid');
  for (const image of images) {
    if (image.size !== 28) continue;
    const card = element('div', undefined, 'image-card');
    card.classList.toggle('incorrect', !image.correct);
    const canvas = element('canvas');
    canvas.width = canvas.height = image.size;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Imagem de ' + image.expected);
    const context = canvas.getContext('2d');
    const pixels = atob(image.pixels);
    const bitmap = context.createImageData(image.size, image.size);
    for (let i = 0; i < pixels.length; i++) {
      const value = pixels.charCodeAt(i);
      bitmap.data.set([value, value, value, 255], i * 4);
    }
    context.putImageData(bitmap, 0, 0);
    card.append(canvas, element('strong', image.predicted), element('span', 'Real: ' + image.expected));
    grid.append(card);
  }
  box.append(grid);
}

function showGridWorld(container, grid, isFinal) {
  const box = section(container, isFinal ? 'Percurso a partir da entrada' : 'Prévia do percurso sem exploração');
  const board = element('div', undefined, 'gridworld');
  board.setAttribute('role', 'img');
  const columns = grid.map[0].length;
  board.style.gridTemplateColumns = 'repeat(' + columns + ', minmax(0, 1fr))';
  board.setAttribute('aria-label', 'Labirinto ' + grid.map.length + ' por ' + columns + ' com entrada, paredes, saída e percurso do agente');
  const status = element('p', '', 'gridworld-status');
  status.setAttribute('role', 'status');
  const trail = new Set();
  const cells = grid.map.flatMap(line => Array.from(line, symbol => {
    const tile = element('span', symbol === 'S' ? 'S' : symbol === 'G' ? 'G' : '', 'grid-tile');
    tile.classList.toggle('wall', symbol === '#');
    tile.classList.toggle('start', symbol === 'S');
    tile.classList.toggle('goal', symbol === 'G');
    board.append(tile);
    return tile;
  }));

  const {path, success, steps} = grid.path;
  const describe = () => {
    status.textContent = success ? 'Chegou à saída em ' + steps + ' passos.'
      : 'A saída não foi alcançada em ' + steps + ' passos.';
  };
  const paint = position => {
    trail.add(path[position]);
    cells.forEach((tile, index) => {
      tile.classList.toggle('visited', trail.has(index));
      tile.classList.toggle('agent', path[position] === index);
    });
  };
  const play = element('button', 'Reproduzir percurso', 'outline compact');
  play.type = 'button';
  play.addEventListener('click', async () => {
    play.disabled = true;
    trail.clear();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      for (let i = 0; i < path.length; i++) {
        if (!board.isConnected) return;
        paint(i);
        status.textContent = 'Passo ' + i + ' de ' + steps;
        if (i < path.length - 1) await new Promise(resolve => setTimeout(resolve, 180));
      }
    } else {
      path.forEach(state => trail.add(state));
      paint(path.length - 1);
    }
    describe();
    play.disabled = false;
  });
  path.forEach(state => trail.add(state));
  paint(path.length - 1);
  describe();
  box.append(board, status);
  if (isFinal) box.append(play);
}

function movingAverage(values, width) {
  return values.map((_, index) => {
    const window = values.slice(Math.max(0, index - width + 1), index + 1);
    return window.reduce((sum, value) => sum + value, 0) / window.length;
  });
}

function renderResults(run) {
  chartObservers.forEach(observer => observer.disconnect());
  chartObservers = [];
  const container = get('results');
  const metrics = get('metrics');
  container.replaceChildren();
  metrics.replaceChildren();
  metrics.hidden = true;
  container.hidden = false;
  get('empty').hidden = true;
  const metric = (label, value) => {
    const cell = element('div', undefined, 'metric');
    cell.append(element('span', label), element('strong', value));
    metrics.append(cell);
    metrics.hidden = false;
  };

  const all = run.lines.join('\n');
  const findRows = pattern => Array.from(all.matchAll(pattern), match => match.slice(1));
  const paired = (title, rows, columns) => {
    if (!rows.length) return;
    chart(container, title, [
      {name: 'Previsto', values: rows.map(row => Number(row[1]))},
      {name: 'Real', values: rows.map(row => Number(row[2]))},
    ], 'Amostra');
    table(container, 'Valores por amostra', columns, rows.map(([name, predicted, actual]) => [name, format(Number(predicted)), format(Number(actual))]));
  };

  switch (run.id) {
    case 1:
    case 5: {
      const rows = findRows(new RegExp('Input: \\[([^\\]]+)\\] => Predicted: (\\d+) \\(raw: (' + digits + ')', 'g'));
      bars(container, 'Probabilidade da classe 1', rows.map(([input,, value]) => ['[' + input + ']', Number(value)]), 1,
        value => format(value * 100, 2) + '%');
      table(container, 'Classes', ['Entrada', 'Prevista', 'Esperada'], rows.map(([input, value]) => {
        const [a, b] = input.split(',').map(Number);
        return ['[' + input + ']', value, a ^ b];
      }));
      if (run.id === 5 && all.includes('Loaded model predictions:')) metric('Checkpoint', 'Recarregado');
      break;
    }
    case 2:
    case 6:
      paired('Previsto × real', findRows(new RegExp('x=(' + digits + ') => predicted=(' + digits + '), actual=(' + digits + ')', 'g')),
        ['x', 'Previsto', 'Real']);
      break;
    case 3: {
      const rows = findRows(/Sample (\d+) predicted class: (\d+), probabilities: ([^\n]+)/g);
      table(container, 'Probabilidades por classe', ['Amostra', 'Classe prevista', 'Classe 0', 'Classe 1', 'Classe 2'],
        rows.map(([index, choice, probabilities]) => [Number(index) + 1, choice,
          ...probabilities.split(',').map(value => format(Number(value) * 100, 2) + '%')]));
      if (rows.length) metric('Amostras exibidas', rows.length);
      break;
    }
    case 4: {
      const values = findRows(new RegExp('Final MSE for (\\w+): (' + digits + ')', 'g'));
      bars(container, 'Erro quadrático médio final', values.map(([name, value]) => [name.toUpperCase(), Number(value), format(Number(value), 7)]),
        Math.max(0, ...values.map(([, value]) => Number(value))));
      break;
    }
    case 7: {
      const rows = findRows(/^(\[[^\]]+\])\s+([\d.-]+)\s+([\d.-]+)\s+\(err:/gm);
      paired('Previsto × real', rows, ['Entrada', 'Previsto', 'Real']);
      const value = all.match(/Average Absolute Error: ([\d.]+)/)?.[1];
      if (value) metric('Erro absoluto médio', format(Number(value), 2));
      break;
    }
    case 8: {
      const rows = findRows(/Testing (.+?)\.\.\.\nInput: ([^\n]+)\nOutput: ([^\n]+)\nDerivative: ([^\n]+)/g);
      if (rows.length) {
        const box = section(container, 'Função de ativação');
        const label = element('label', 'Selecionar função', 'field');
        const chooser = element('select');
        for (const [name] of rows) chooser.append(element('option', name));
        label.append(chooser);
        const target = element('div');
        box.append(label, target);
        const draw = () => {
          const [, x, y, derivative] = rows[chooser.selectedIndex];
          target.replaceChildren();
          const [inputs, output, gradients] = [x, y, derivative].map(value => value.split(',').map(Number));
          chart(target, 'Saída e derivada', [{name: 'Saída', values: output}, {name: 'Derivada', values: gradients}], 'Posição da entrada');
          table(target, 'Valores calculados', ['Entrada', 'Saída', 'Derivada'], inputs.map((value, i) =>
            [format(value), format(output[i]), format(gradients[i])]));
        };
        chooser.addEventListener('change', draw);
        draw();
      }
      break;
    }
    case 9: {
      const rows = findRows(/^(\d{4}-\d{2}-\d{2})\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)/gm);
      if (rows.length) {
        chart(container, 'Fechamentos', [
          {name: 'Previsto', values: rows.map(row => Number(row[1]))},
          {name: 'Real', values: rows.map(row => Number(row[2]))},
          {name: 'Anterior', values: rows.map(row => Number(row[4]))},
        ], 'Pregão');
        table(container, 'Avaliação por pregão', ['Data', 'Previsto', 'Real', 'Erro abs.', 'Anterior'],
          rows.map(([date, ...values]) => [date, ...values.map(value => format(Number(value), 2))]));
      }
      const mae = all.match(/MAE no teste — rede: ([\d.]+) \| fechamento anterior: ([\d.]+)/);
      if (mae) {
        metric('MAE da rede', format(Number(mae[1])));
        metric('MAE do fechamento anterior', format(Number(mae[2])));
      }
      const forecast = all.match(/Previsão para o pregão seguinte ao último registro: ([\d.]+)/)?.[1];
      const latest = all.match(/Último fechamento disponível \(([^)]+)\): ([\d.]+)/);
      if (forecast) metric('Próximo fechamento', format(Number(forecast), 2));
      if (latest) metric('Último fechamento · ' + latest[1], format(Number(latest[2]), 2));
      break;
    }
    case 10: {
      const continuation = all.match(/^Continuação: (.+)$/m)?.[1];
      if (continuation) section(container, 'Continuação gerada').append(element('p', continuation, 'chip'));
      const tokens = findRows(/^ +(.+?) +([\d.]+)%$/gm);
      bars(container, 'Próximos tokens', tokens.map(([token, value]) => [token, Number(value)]), 100,
        value => format(value, 2) + '%');
      const vectors = findRows(/^Vetor de «(.+?)» (antes|depois): +\[([^\]]+)\]$/gm);
      if (vectors.length) chart(container, 'Embedding de «' + vectors[0][0] + '»', vectors.map(([, name, items]) =>
        ({name, values: items.split(',').map(Number)})), 'Componente');
      break;
    }
    case 11: {
      const accuracy = all.match(/Acurácia no teste oficial: ([\d.]+)% \((\d+\/\d+)\)/);
      if (accuracy) metric('Acurácia no teste', format(Number(accuracy[1]), 2) + '% · ' + accuracy[2]);
      if (run.images.length) {
        showImages(container, run.images);
      } else if (run.fashionProgress) {
        const {epoch, total, images} = run.fashionProgress;
        metric('Época concluída', epoch + '/' + total);
        metric('Acertos na amostra de treino', images.filter(image => image.correct).length + '/' + images.length);
        showImages(container, images, 'Prévia em imagens de treino');
      }
      const classes = findRows(/^  ([\p{L}]+): (\d+)\/(\d+)$/gmu);
      bars(container, 'Acertos por classe', classes.map(([name, correct, total]) =>
        [name, total === '0' ? 0 : Number(correct) / Number(total), correct + '/' + total]), 1);
      break;
    }
    case 12: {
      const grid = run.grid ?? run.gridProgress;
      if (!grid) break;
      const isFinal = Boolean(run.grid);
      if (isFinal) {
        metric('Chegadas do agente', grid.trained.successes + '/' + grid.trained.total);
        metric('Chegadas ao acaso', grid.baseline.successes + '/' + grid.baseline.total);
      } else {
        metric('Episódio concluído', grid.episode + '/' + grid.total);
        metric('Exploração na prévia', 'Desativada');
      }
      showGridWorld(container, grid, isFinal);
      if (isFinal) {
        table(container, 'Avaliação nos mesmos pontos de partida', ['Política', 'Chegadas', 'Recompensa média', 'Passos nos acertos'],
          [['Treinada', grid.trained], ['Aleatória', grid.baseline]].map(([name, policy]) => [
            name, policy.successes + '/' + policy.total, format(policy.averageReward, 3),
            policy.averageSuccessSteps === null ? '—' : format(policy.averageSuccessSteps, 1),
          ]));
      }
      chart(container, 'Recompensa ao longo do treino',
        [{name: 'Média móvel de até 10 episódios', values: movingAverage(grid.history.map(row => row.reward), 10)}], 'Episódio');
      chart(container, 'Passos ao longo do treino',
        [{name: 'Média móvel de até 10 episódios', values: movingAverage(grid.history.map(row => row.steps), 10)}], 'Episódio');
      break;
    }
  }

  if (run.losses.size) {
    const lossSeries = Array.from(run.losses, ([name, values]) => ({name, values}));
    if (run.validationLosses.length) lossSeries.push({name: 'Validação', values: run.validationLosses});
    chart(container, 'Perda por época', lossSeries, 'Época');
    if (run.learningRates.length) {
      chart(container, 'Taxa de aprendizado usada', [{name: 'Taxa', values: run.learningRates}], 'Época');
    }
    const values = [...run.losses.values()].at(-1);
    metric(run.state === 'success' ? 'Última perda' : 'Perda registrada', format(values.at(-1), 6));
  }

  if (!container.childNodes.length && metrics.hidden) {
    container.hidden = true;
    get('empty').hidden = false;
    get('empty').querySelector('strong').textContent = run.state === 'running' ? 'Executando o exemplo' : 'Sem resultados gráficos';
    get('empty').querySelector('span').textContent = run.state === 'running'
      ? 'O console mostra o progresso do script.' : 'Confira os detalhes no console.';
  }
}

function showRun() {
  const run = runs.get(selected);
  const status = run?.label ?? 'Pronto para executar';
  get('status').textContent = status;
  get('status-dot').className = 'status-dot ' + (run?.state ?? '');
  get('time').textContent = run ? format(run.seconds, 1) + ' s' : '—';
  get('run').disabled = Boolean(running) || location.protocol === 'file:';
  get('cancel').hidden = !running;
  get('cancel').textContent = running && running.id !== selected ? 'Cancelar exemplo em execução' : 'Cancelar';
  get('copy').disabled = !run?.lines.length;
  if (run) {
    const log = get('log');
    const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 35;
    log.textContent = run.lines.slice(-450).join('\n') || 'Iniciando…';
    if (follow) log.scrollTop = log.scrollHeight;
    renderResults(run);
  } else {
    chartObservers.forEach(observer => observer.disconnect());
    chartObservers = [];
    get('log').textContent = 'Aguardando execução…';
    get('results').hidden = get('metrics').hidden = true;
    get('empty').hidden = false;
    get('empty').querySelector('strong').textContent = 'Os resultados aparecem aqui';
    get('empty').querySelector('span').textContent = 'Execute o exemplo para visualizar a saída da rede.';
  }
}

function processEvent(run, event) {
  if (event.type === 'lines') {
    for (const line of event.lines) {
      if (line.startsWith('@grid-progress ')) {
        const update = JSON.parse(line.slice('@grid-progress '.length));
        update.history = [...(run.gridProgress?.history ?? []), ...update.history];
        run.gridProgress = update;
        continue;
      }
      if (line.startsWith('@fashion-progress ')) {
        run.fashionProgress = JSON.parse(line.slice('@fashion-progress '.length));
        continue;
      }
      if (line.startsWith('@grid ')) {
        run.grid = JSON.parse(line.slice(6));
        continue;
      }
      if (line.startsWith('@image ')) {
        run.images.push(JSON.parse(line.slice(7)));
        continue;
      }
      run.lines.push(line);
      const optimizer = line.match(/^Training with optimizer: (\w+)/)?.[1];
      if (optimizer) run.series = optimizer.toUpperCase();
      const loss = line.match(new RegExp('^Epoch (\\d+): Loss = (' + digits + ')'));
      if (loss && Number.isFinite(Number(loss[2]))) {
        if (!run.losses.has(run.series)) run.losses.set(run.series, []);
        run.losses.get(run.series).push(Number(loss[2]));
        const validation = line.match(new RegExp(', Validation loss = (' + digits + ')'))?.[1];
        const rate = line.match(new RegExp(', Learning rate = (' + digits + ')'))?.[1];
        if (validation !== undefined) run.validationLosses.push(Number(validation));
        if (rate !== undefined) run.learningRates.push(Number(rate));
      }
    }
  }
  if (event.type === 'heartbeat' || event.type === 'end') run.seconds = event.seconds;
  if (event.type === 'end') {
    if (event.message) run.lines.push(event.message);
    run.state = event.code === 0 && !event.message ? 'success' : 'error';
    run.label = run.state === 'success' ? 'Execução concluída' : 'Falha na execução';
  }
}

async function runExample(event) {
  event.preventDefault();
  if (running || !get('settings').reportValidity()) return;
  const id = selected;
  const controller = new AbortController();
  const run = {id, controller, lines: [], images: [], losses: new Map(), validationLosses: [], learningRates: [], series: 'Perda', seconds: 0,
    state: 'running', label: 'Em execução'};
  const data = new FormData(get('settings'));
  const options = {};
  runs.set(id, run);
  running = run;
  showRun();
  try {
    if (id === 2) options.activation = data.get('activation');
    if (id === 9) {
      options.ticker = String(data.get('ticker')).toUpperCase();
      options.forecast = data.get('mode') === 'forecast';
      const csv = data.get('csv');
      if (csv?.size > 512000) throw new Error('O CSV deve ter até 512 KB.');
      if (csv?.size) options.csv = await csv.text();
    }
    if (id === 10) {
      options.prompt = data.get('prompt');
      options.optimizer = data.get('optimizer');
    }
    if (id === 11 || id === 12) for (const [key, value] of data) options[key] = ['activation', 'optimizer', 'schedule'].includes(key) ? value : Number(value);

    const response = await fetch('executar', {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-Requested-With': 'ExamplesPanel'},
      body: JSON.stringify({id, options}), signal: controller.signal,
    });
    if (!response.ok) {
      const failure = await response.json().catch(() => ({}));
      throw new Error(failure.message ?? 'O servidor PHP não conseguiu iniciar o exemplo.');
    }
    let pending = '', lastUpdate = 0;
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      pending += value;
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) if (line) processEvent(run, JSON.parse(line));
      const now = performance.now();
      if (selected === id && now - lastUpdate > 300) {
        showRun();
        lastUpdate = now;
      }
    }
    if (run.state === 'running') throw new Error('O servidor interrompeu a execução.');
  } catch (error) {
    run.state = error.name === 'AbortError' ? '' : 'error';
    run.label = error.name === 'AbortError' ? 'Execução cancelada' : 'Falha na execução';
    if (error.name !== 'AbortError') run.lines.push(error.message);
  } finally {
    running = null;
    showRun();
  }
}

get('settings').addEventListener('submit', runExample);
get('cancel').addEventListener('click', () => running?.controller.abort());
get('copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(runs.get(selected).lines.join('\n'));
    get('copy').textContent = 'Copiado';
    setTimeout(() => { get('copy').textContent = 'Copiar'; }, 1000);
  } catch {
    get('log').focus();
  }
});
if (location.protocol === 'file:') {
  get('local-message').hidden = false;
  get('connection').textContent = 'Servidor necessário';
}
buildMenu();
selectExample(1);
