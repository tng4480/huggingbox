import { wordMap } from "./similarity";

self.onmessage = (event: MessageEvent<{ rows: string[]; query: string }>) => {
  try {
    self.postMessage({ result: wordMap(event.data.rows, event.data.query) });
  } catch (error) {
    self.postMessage({ error: String(error) });
  }
};
