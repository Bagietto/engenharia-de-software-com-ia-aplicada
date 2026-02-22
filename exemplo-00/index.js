import tf, { callbacks, train } from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential();

    /*
    Primeira camada da rede:
    - inputShape: [7] (7 características de entrada: idade, 3 cores, 3 localizações)
    - units: 80 (número de neurônios na camada oculta)
    - activation: 'relu' (função de ativação ReLU para introduzir não linearidade)

    A ReLu é uma função de ativação que retorna o valor de entrada se for positivo, 
    ou zero se for negativo. Ela é amplamente utilizada em redes neurais por ajudar a evitar 
    o problema do gradiente desaparecido e permitir que a rede aprenda representações complexas dos dados.

    */
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }));

    // Saida: neurônios de saída correspondem às categorias a serem previstas (premium, medium, basic)
    // activation 'softmax' é usada para problemas de classificação, pois converte as saídas em probabilidades que somam 1.
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    // Compilamos o modelo com otimizador e função de perda adequados para classificação
    model.compile({
        optimizer: 'adam', // Otimizador Adam é eficiente para muitos tipos de problemas
        loss: 'categoricalCrossentropy', // Função de perda para classificação multiclasse
        metrics: ['accuracy'] // Métrica para avaliar a acurácia durante o treinamento
    });

    // Treinamos o modelo com os dados de entrada (inputXs) e as labels (outputYs)
    await model.fit(inputXs, outputYs, {
        epochs: 100, // Número de épocas para treinar o modelo
        batchSize: 32, // Tamanho do lote para atualização dos pesos
        shuffle: true, // Embaralha os dados a cada época para melhorar o aprendizado
        verbose: 0, // Define o nível de verbosidade (0 = silencioso)
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if (epoch % 10 === 0) { // Imprime o progresso a cada 10 épocas
                    console.log(`Época ${epoch}: perda = ${logs.loss}, acurácia = ${logs.acc}`);
                }
            }
        }
    });

    return model;
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

const models = trainModel(inputXs, outputYs);   
inputXs.print();
outputYs.print();
