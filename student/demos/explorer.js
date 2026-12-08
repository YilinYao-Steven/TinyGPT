(() => {
    const examples = ['the dragon went to the', 'the robot went to the', 'the cat went to the',
        'the dragon found a', 'the robot found a', 'the cat found a'];
    const panels = document.querySelector('#panels');
    const input = document.querySelector('#prompt');
    const preset = document.querySelector('#preset');
    const status = document.querySelector('#status');
    let model;
    let view;

    const escape = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
    const indices = (items) => items.map((_, i) => i);
    const number = (value) => value !== 0 && Math.abs(value) < 0.0001 ? value.toExponential(3) : value.toFixed(4);
    const code = (value) => `<code>${escape(value)}</code>`;
    const labelAt = (position) => `${position} · ${model.tokens[position]}`;

    function table(caption, headings, rows, className = '') {
        return `<div class="scroll" tabindex="0" role="region" aria-label="${escape(caption)}">
          <table class="${className}" aria-label="${escape(caption)}">
            <thead><tr>${headings.map((label) => `<th scope="col">${label}</th>`).join('')}</tr></thead>
            <tbody>${rows.map(([label, ...cells]) => `<tr><th scope="row">${label}</th>${cells.map((cell) => `<td>${cell}</td>`).join('')}</tr>`).join('')}</tbody>
          </table>
        </div>`;
    }

    function section(title, body) {
        return `<section><h2>${title}</h2>${body}</section>`;
    }

    function choices(key, title, values, formatLabel = String) {
        return `<div><label for="${key}">${title}</label>
          <select id="${key}" data-choice="${key}">${values.map((value) =>
            `<option value="${value}" ${view[key] === value ? 'selected' : ''}>${escape(formatLabel(value))}</option>`).join('')}
          </select></div>`;
    }

    function vectors(caption, columns) {
        return table(caption, ['Entry', ...columns.map(([label]) => label)],
            indices(columns[0][1]).map((i) => [i, ...columns.map(([, data]) => number(data[i]))]), 'numeric');
    }

    function tokenTable() {
        return table('Tokens and their IDs', ['Position', 'Read from input', 'Token used by model', 'Vocabulary ID'],
            model.ids.map((id, i) => [i, code(model.raw[i]), code(model.tokens[i]), id]));
    }

    function embedding() {
        const { token, compare } = view;
        const sameID = model.ids[token] === model.ids[compare];
        return section('Find the token ID', `<p>The tokenizer inserts ${code('<bos>')} at position 0. The ID is a lookup index in <a href="../data/vocab.txt">vocab.txt</a>. Position tells you where the token appears in this input.</p>${tokenTable()}`) +
            section('Look up and add two vectors', `<div class="fields">${choices('token', 'Position to inspect', indices(model.ids), labelAt)}</div>
                <p>At position <strong>${token}</strong>, ${code(model.tokens[token])} has ID <strong>${model.ids[token]}</strong>. Find these two rows in <a href="../include/weights.h">weights.h</a>.</p>
                <p>${code(`weight_token_embeddings[${model.ids[token]}]`)} represents the word. ${code(`weight_position_embeddings[${token}]`)} represents its place in this input.</p>
                ${vectors('Add the first two columns row by row', [['Token vector', model.tokenVectors[token]], ['Position vector', model.positionVectors[token]], ['Sum', model.x[token]]])}
                <p class="callout">Entry 0 is ${number(model.tokenVectors[token][0])} + ${number(model.positionVectors[token][0])} = <strong>${number(model.x[token][0])}</strong>. Repeat for entries 1–7 to fill ${code(`x[${token}]`)} in ${code('make_embeddings()')}.</p>`) +
            section('Compare two positions', `<div class="fields">${choices('compare', 'Compare with', indices(model.ids), labelAt)}</div>
                <p>${sameID ? 'These tokens have the same ID and share a token vector.' : 'These tokens have different IDs, so they look up different token vectors.'}
                ${token === compare ? 'Pick another position to compare.' : 'Their position vectors come from different rows.'}</p>
                ${vectors('Compare the inputs and resulting vectors', [
                    [`Token at ${token}`, model.tokenVectors[token]], [`Token at ${compare}`, model.tokenVectors[compare]],
                    [`Position ${token}`, model.positionVectors[token]], [`Position ${compare}`, model.positionVectors[compare]],
                    [`Sum at ${token}`, model.x[token]], [`Sum at ${compare}`, model.x[compare]]])}`);
    }

    function render(restoreFocus = '') {
        panels.innerHTML = embedding();
        if (restoreFocus) document.getElementById(restoreFocus)?.focus({ preventScroll: true });
    }

    function run(prompt) {
        try {
            model = TinyGPT.run(prompt);
        } catch (error) {
            status.textContent = error.message;
            status.dataset.error = '';
            return;
        }
        delete status.dataset.error;
        input.value = prompt;
        preset.value = examples.includes(prompt) ? prompt : '';
        const repeat = model.ids.indexOf(model.ids[model.last]);
        view = { token: model.last, compare: repeat === model.last ? 0 : repeat };
        for (const link of document.querySelectorAll('[data-stage]')) {
            const path = link.getAttribute('href').split('?')[0];
            link.href = `${path}?${new URLSearchParams({ prompt })}`;
        }
        status.textContent = `${model.ids.length - 1} input tokens, plus the start token.`;
        render();
    }

    preset.innerHTML = `<option value="">Custom input</option>${examples.map((prompt) => `<option>${prompt}</option>`).join('')}`;
    preset.addEventListener('change', () => { if (preset.value) run(preset.value); else input.focus(); });
    document.querySelector('#prompt-form').addEventListener('submit', (event) => {
        event.preventDefault();
        run(input.value.trim());
    });
    panels.addEventListener('change', (event) => {
        const { choice } = event.target.dataset;
        if (!choice) return;
        view[choice] = Number(event.target.value);
        render(event.target.id);
    });
    const initialPrompt = new URLSearchParams(location.search).get('prompt');
    if (initialPrompt) {
        // Keep the default example usable even if a shared link contains an invalid prompt.
        run(examples[0]);
        run(initialPrompt);
    } else {
        run(examples[0]);
    }
})();
