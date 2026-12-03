import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const [source, color, seed, budget, mode] = process.argv.slice(2);
const moduleUrl = name => pathToFileURL(source + '/src/' + name + '.js').href;
const { FogChess, boardToUnits } = await import(moduleUrl('FogChess'));
const { getVisibleSquares } = await import(moduleUrl('board'));
const { ChessObscuroAgent } = await import(moduleUrl('ObscuroAgent'));
const { getExactBelief } = await import(moduleUrl('exactBelief'));
const { fromFEN } = await import(moduleUrl('fen'));
const players = [{ id: 'white' }, { id: 'black' }];
const other = color === 'white' ? 'black' : 'white';
const pieceNames = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const squares = Array.from({ length: 64 }, (_, i) => 'abcdefgh'[i % 8] + (1 + (i >> 3)));
let state = Number(seed) >>> 0;
const rng = () => {
  state = (Math.imul(1664525, state) + 1013904223) >>> 0;
  return state / 4294967296;
};
Math.random = rng;
const agent = new ChessObscuroAgent({ rng });

function observation(frame) {
  const board = {};
  const forMask = {};
  for (let i = 0; i < squares.length; i++) {
    const char = frame.view[i], square = squares[i];
    if (char === '-') continue;
    if (char === '?') {
      // A dark pawn push is blocked. Empty diagonal squares can still become
      // visible under the JS convention and contain no piece in the real view.
      forMask[square] = { ownerId: other };
      continue;
    }
    const lower = char.toLowerCase();
    board[square] = forMask[square] = {
      type: pieceNames[lower], ownerId: lower === char ? 'black' : 'white',
      position: square, id: square + char,
    };
  }
  const visible = getVisibleSquares(forMask, color);
  const epPawn = frame.ep && frame.ep[0] + (color === 'white' ? '5' : '4');
  for (const square of Object.keys(board)) {
    // The course observation explicitly reveals the capturable pawn.
    if (!visible.has(square) && square !== epPawn) delete board[square];
  }
  const result = FogChess.createInitialState(players, {
    board, toMove: frame.ply % 2 === 0 ? 'white' : 'black',
    turnNumber: 1 + (frame.ply >> 1),
    castlingRights: {
      [color]: { kingSide: frame.kingSide, queenSide: frame.queenSide },
      [other]: { kingSide: false, queenSide: false },
    },
    enPassantTarget: frame.ep, aiTimeMs: Number(budget),
  });
  return { ...result, units: boardToUnits(board), viewerId: color, visibleSquares: [...visible] };
}

function uci(action) {
  const promotion = action.payload?.promote;
  return action.from + action.to + (promotion ? (promotion === 'knight' ? 'n' : promotion[0]) : '');
}

function assertLegal(view, expected) {
  // A masked blocker on a pawn's intermediate square can make the JS
  // observation generator offer a double push. The canonical wire knows
  // those pushes are blocked. Only retain actions both generators permit.
  const allowed = new Set(expected);
  const legal = FogChess.getLegalActions(view, color).filter(action => allowed.has(uci(action)));
  const actual = legal.map(uci).sort();
  if (JSON.stringify(actual) !== JSON.stringify([...expected].sort())) {
    throw new Error('Legal moves disagree: ' + JSON.stringify({ actual, expected, ply: view.turnNumber }));
  }
  return legal;
}

async function processTurn(request) {
  for (const frame of request.frames) {
    if (frame.ply !== 0) FogChess.onActionObserved(observation(frame), color);
  }
  const root = observation(request.root);
  const legal = assertLegal(root, request.legal);
  // Both agents return early for a forced move. Keep the belief history intact.
  if (legal.length === 1) {
    FogChess.beliefPopulation(root, color);
    FogChess.onActionCommitted(root, color, legal[0]);
    return { move: uci(legal[0]), forced: true };
  }
  const action = await agent.chooseAction(root, legal);
  if (!legal.includes(action)) throw new Error('Agent returned an action outside the root list');
  const exact = getExactBelief(root, color);
  const analysis = agent.lastAnalysis ?? {};
  return { move: uci(action), exact: exact.exact, support: exact.P?.n, worlds: analysis.worlds };
}

console.log('ready');
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  const request = JSON.parse(line);
  if (request.auditFen) {
    if (mode !== '--audit') throw new Error('Full FEN is only accepted by the offline audit');
    const real = FogChess.getVisibleState(
      FogChess.createInitialState(players, fromFEN(request.auditFen)), color,
    );
    const adapted = observation(request.root);
    const viewKey = view => [...view.visibleSquares].sort()
      .map(square => [square, view.board[square]?.type, view.board[square]?.ownerId]);
    if (JSON.stringify(viewKey(real)) !== JSON.stringify(viewKey(adapted))) {
      throw new Error('View translation disagrees with native fog at ' + request.auditFen);
    }
    if (request.legal) assertLegal(adapted, request.legal);
    console.log('{}');
  } else {
    console.log(JSON.stringify(await processTurn(request)));
  }
}
process.exit(0);
