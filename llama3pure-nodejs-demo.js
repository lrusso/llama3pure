import llama3pure from "./llama3pure-js-engine.js"
import { fileURLToPath } from "url"
import path from "path"
import fs from "fs"

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const modelPath = path.resolve(__dirname, "gemma-3-270m-it-Q8_0.gguf")

function readFileAsArrayBuffer(filePath) {
  const fd = fs.openSync(filePath, "r")
  const fileSize = fs.fstatSync(fd).size
  const arrayBuffer = new ArrayBuffer(fileSize)
  const fileUint8 = new Uint8Array(arrayBuffer)
  const chunkSize = 256 * 1024 * 1024
  let pos = 0
  while (pos < fileSize) {
    const toRead = Math.min(chunkSize, fileSize - pos)
    fs.readSync(fd, fileUint8, pos, toRead, pos)
    pos = pos + toRead
  }
  fs.closeSync(fd)
  return arrayBuffer
}

function main() {
  llama3pure({
    type: "load",
    model: readFileAsArrayBuffer(modelPath),
    cbRender: function (token) {
      process.stdout.write(token)
    },
    systemPrompt: "You are a helpful assistant.",
    maxTokens: 256,
    contextSize: 2048,
    temperature: 0.8,
    topP: 0.95,
    minP: 0.05,
    topK: 40,
  })

  llama3pure({
    type: "generate",
    chatHistory: [
      { type: "user", text: "Tell me in one line what Microsoft is." },
      {
        type: "model",
        response: [
          "Microsoft is a global technology leader known for its innovative products and services.",
        ],
      },
      { type: "user", text: "Tell me in one line who the founders are." },
    ],
  })

  process.stdout.write("\n")
}

main()
