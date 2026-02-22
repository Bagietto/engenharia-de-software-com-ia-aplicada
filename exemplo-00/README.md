# Exemplo 00: Classificação com TensorFlow.js e Node.js 🚀

Este projeto faz parte do **Módulo 01: Fundamentos de IA e LLMs para Programadores**. Ele demonstra como criar, treinar e executar uma rede neural simples utilizando a biblioteca `@tensorflow/tfjs-node` para classificar perfis de usuários em categorias (Premium, Medium ou Basic).

## 📋 Sobre o Projeto

O objetivo é prever a categoria de um cliente com base em 3 características principais:
1. **Idade** (Normalizada entre 0 e 1).
2. **Cor Favorita** (Azul, Vermelho, Verde - via *One-hot Encoding*).
3. **Localização** (São Paulo, Rio, Curitiba - via *One-hot Encoding*).

A arquitetura da rede utiliza uma camada oculta com ativação **ReLU** e uma camada de saída com **Softmax**, ideal para problemas de classificação multiclasse.

## 🛠️ Tecnologias Utilizadas

*   **Node.js**: v20.x (Recomendado via [nvm](https://github.com)).
*   **TensorFlow.js for Node**: `@tensorflow/tfjs-node@4.22`.
*   **ES Modules**: Utilização de `import/export` no Node.js.

## 🚀 Como Rodar o Projeto

### 1. Pré-requisitos
Certifique-se de ter o Node.js 20 instalado para evitar conflitos com módulos nativos do Windows:
```bash
nvm install 20
nvm use 20
