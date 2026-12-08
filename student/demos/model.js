// Tokenization and embedding lookup for the offline embedding demo.
const TinyGPT = (() => {
    const data = MODEL_DATA;
    // Match the single-precision sums in the C++ embedding step.
    function run(prompt) {
        const raw = prompt.match(/[A-Za-z0-9_]+|\./g) || [];
        if (!raw.length) throw new Error('Enter a prompt with at least one token.');
        if (raw.length >= data.position_embeddings.length) throw new Error('This prompt has more than seven tokens. Shorten it and try again.');
        const ids = [1, ...raw.map((word) => Math.max(0, data.vocabulary.indexOf(word.slice(0, 63).toLowerCase())))];
        const tokens = ids.map((id) => data.vocabulary[id]);
        const tokenVectors = ids.map((id) => data.token_embeddings[id].map(Math.fround));
        const positionVectors = ids.map((_, position) => data.position_embeddings[position].map(Math.fround));
        const x = tokenVectors.map((vector, i) =>
            vector.map((value, d) => Math.fround(value + positionVectors[i][d])));
        const last = ids.length - 1;
        return { raw: ['<bos>', ...raw], ids, tokens, tokenVectors, positionVectors, x, last };
    }

    return { run };
})();
