(() => {
    const inputs = [[1, 1], [2, 0], [0, 1], [0, 2]];
    const matrices = {
        q: [[1, 0], [0, 1]],
        k: [[1, 0], [0, 0.5]],
        v: [[0, 1], [1, 0]],
    };
    const project = ([a, b], matrix) => matrix[0].map((weight, j) => a * weight + b * matrix[1][j]);
    const dot = ([a, b], [c, d]) => a * c + b * d;
    const vectorText = (vector) => `[${vector.map((n) => Number(n.toFixed(3))).join(', ')}]`;

    const diagram = document.getElementById('diagram');
    const canvas = document.getElementById('connections');
    const output = document.getElementById('output');
    const grow = document.getElementById('grow');
    const calculate = document.getElementById('calculate');
    const reset = document.getElementById('reset');
    const status = document.getElementById('step-status');
    let stage = 0;
    let vectors;

    const positions = inputs.map((input, index) => {
        const i = index + 1;
        const position = document.createElement('div');
        position.className = 'position';
        position.innerHTML = `
          <div class="attention-vector" data-kind="x"><strong>x<sub>${i}</sub></strong><small>${vectorText(input)}</small></div>
          <div class="vector-group" hidden>
            ${Object.keys(matrices).map((kind) => `
              <div class="attention-vector" data-kind="${kind}"><strong>${kind}<sub>${i}</sub></strong><small></small></div>`).join('')}
          </div>
          <div class="attention-score" hidden></div>`;
        document.getElementById('positions').append(position);
        return {
            input: position.querySelector('[data-kind="x"]'),
            group: position.querySelector('.vector-group'),
            query: position.querySelector('[data-kind="q"]'),
            key: position.querySelector('[data-kind="k"]'),
            value: position.querySelector('[data-kind="v"]'),
            score: position.querySelector('.attention-score'),
        };
    });

    function drawConnections() {
        const bounds = canvas.getBoundingClientRect();
        const pixelRatio = window.devicePixelRatio || 1;
        canvas.width = Math.ceil(bounds.width * pixelRatio);
        canvas.height = Math.ceil(bounds.height * pixelRatio);
        const ctx = canvas.getContext('2d');
        ctx.scale(pixelRatio, pixelRatio);

        function arrow(from, to, color) {
            const start = from.getBoundingClientRect();
            const end = to.getBoundingClientRect();
            const x1 = start.left + start.width / 2 - bounds.left;
            const y1 = start.top - bounds.top;
            const x2 = end.left + end.width / 2 - bounds.left;
            const y2 = end.bottom - bounds.top;
            const mid = (y1 + y2) / 2;
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.bezierCurveTo(x1, mid, x2, mid, x2, y2);
            ctx.moveTo(x2 - 3, y2 + 5);
            ctx.lineTo(x2, y2);
            ctx.lineTo(x2 + 3, y2 + 5);
            ctx.stroke();
        }

        if (stage === 0) return;
        for (const { input, query, key, value, score } of positions) {
            arrow(input, query, '#a36049');
            arrow(input, key, '#a17d24');
            arrow(input, value, '#497e9b');
            if (stage === 2) {
                arrow(positions[0].query, score, '#a36049');
                arrow(key, score, '#a17d24');
                arrow(value, score, '#497e9b');
                arrow(score, output, '#39775a');
            }
        }
    }

    function growVectors() {
        vectors = inputs.map((input) => Object.fromEntries(
            Object.entries(matrices).map(([kind, matrix]) => [kind, project(input, matrix)])));
        stage = 1;
        positions.forEach(({ group, query, key, value }, i) => {
            for (const [kind, element] of [['q', query], ['k', key], ['v', value]]) {
                element.querySelector('small').textContent = vectorText(vectors[i][kind]);
            }
            group.hidden = false;
            group.classList.add('reveal');
        });
        grow.disabled = true;
        calculate.disabled = false;
        reset.disabled = false;
        status.textContent = 'Each input has branched into a query, a key, and a value. Calculate p₁ to use the first query.';
        calculate.focus();
        drawConnections();
    }

    function calculateFirstOutput() {
        const scores = vectors.map(({ k }) => dot(vectors[0].q, k) / Math.sqrt(2));
        const max = Math.max(...scores);
        const exponentials = scores.map((score) => Math.exp(score - max));
        const denominator = exponentials.reduce((sum, value) => sum + value, 0);
        const weights = exponentials.map((value) => value / denominator);
        const contributions = vectors.map(({ v }, i) => v.map((value) => value * weights[i]));
        const result = contributions.reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);

        stage = 2;
        positions.forEach(({ score }, i) => {
            const j = i + 1;
            score.innerHTML = `<span>s<sub>1,${j}</sub> = ${scores[i].toFixed(3)}</span>
                <span>α<sub>1,${j}</sub> = ${weights[i].toFixed(3)}</span>
                <span>α<sub>1,${j}</sub>v<sub>${j}</sub> = ${vectorText(contributions[i])}</span>`;
            score.hidden = false;
            score.classList.add('reveal');
        });
        output.innerHTML = `<strong>p<sub>1</sub> = ${vectorText(result)}</strong><small>Sum of the four contributions</small>`;
        output.hidden = false;
        output.classList.add('reveal');
        calculate.disabled = true;
        status.textContent = 'The first query scores each key. Softmax weights the values, and their sum is p₁.';
        reset.focus();
        drawConnections();
    }

    function resetDiagram() {
        stage = 0;
        for (const element of [output, ...positions.flatMap(({ group, score }) => [group, score])]) {
            element.hidden = true;
            element.classList.remove('reveal');
        }
        grow.disabled = false;
        calculate.disabled = true;
        reset.disabled = true;
        status.textContent = 'Each input vector has two numbers in this example.';
        grow.focus();
        drawConnections();
    }

    grow.addEventListener('click', growVectors);
    calculate.addEventListener('click', calculateFirstOutput);
    reset.addEventListener('click', resetDiagram);
    diagram.addEventListener('animationend', drawConnections);
    new ResizeObserver(drawConnections).observe(diagram);

    const prompt = new URLSearchParams(location.search).get('prompt');
    if (prompt) {
        const search = new URLSearchParams({ prompt });
        for (const link of document.querySelectorAll('[data-stage]')) {
            link.href = `${link.getAttribute('href')}?${search}`;
        }
    }
})();
