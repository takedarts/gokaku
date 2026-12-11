import argparse
from typing import List, Tuple

from deepshogi.board import Board
from deepshogi.config import BOARD_SIZE, get_color_name
from deepshogi.gpu import parse_gpu_ids
from deepshogi.loader import open_processor
from deepshogi.player import parse_move16
from deepshogi.usi import usi_move_to_string

# Characters allowed in the board part of an SFEN string
SFEN_BOARD_CHARS = set('KRBGSNLPkrbgsnlp123456789+/')

# Characters allowed in the hand part of an SFEN string
SFEN_HAND_CHARS = set('RBGSNLPrbgsnlp0123456789')


def normalize_sfen(sfen: str) -> str | None:
    '''Normalize an SFEN string into the format accepted by the native board initialization.
    Removes a leading `position sfen ` or `sfen `, and appends `1` if the move number is omitted.
    Args:
        sfen (str): Input SFEN string
    Returns:
        str | None: SFEN string in the "board turn hands move-number" format,
            or None if the format is invalid
    '''
    # Split into fields by whitespace
    fields = sfen.split()

    # Remove a leading `position` and `sfen`
    if fields[:1] == ['position']:
        fields = fields[1:]

    if fields[:1] == ['sfen']:
        fields = fields[1:]

    # Treat an omitted move number as the first move
    if len(fields) == 3:
        fields.append('1')

    # Treat a mismatched number of fields as an invalid format
    if len(fields) != 4:
        return None

    # Check the number of board rows, the turn, and the move number format
    if len(fields[0].split('/')) != BOARD_SIZE:
        return None

    if fields[1] not in ('b', 'w') or not fields[3].isdigit():
        return None

    # Check that the board and hand parts contain no disallowed characters
    if any(c not in SFEN_BOARD_CHARS for c in fields[0]):
        return None

    if fields[2] != '-' and any(c not in SFEN_HAND_CHARS for c in fields[2]):
        return None

    return ' '.join(fields)


def parse_args() -> argparse.Namespace:
    '''Parse the arguments specifying the model and the SFEN string used for evaluation.
    Returns:
        argparse.Namespace: Model path, normalized SFEN string, and execution devices
    '''
    # Register the model, the board to evaluate, and the execution devices.
    parser = argparse.ArgumentParser(description='Predict a board by the model')
    parser.add_argument('model', type=str, help='Path to an ExportedProgram or compiled PT2 model')
    parser.add_argument(
        'sfen', type=str, nargs='+',
        help='SFEN string of the board (quotes are optional)')
    parser.add_argument(
        '--gpus', type=parse_gpu_ids, default=None,
        help='GPU IDs (comma-separated), or -1 for CPU. EP compilation uses the first ID '
             '(default: all GPUs of the same model as the first for EP, '
             'all compatible devices for PT2)')

    args = parser.parse_args()

    # Join the whitespace-separated SFEN string, then check and normalize its format
    sfen_string = ' '.join(args.sfen)
    sfen = normalize_sfen(sfen_string)

    if sfen is None:
        parser.error(f'invalid SFEN string: {sfen_string}')

    args.sfen = sfen

    return args


def main() -> None:
    '''Show the value of the specified board and the policy value of each legal move.'''
    # Get the model and the board to evaluate.
    args = parse_args()

    # Create the board from the SFEN string and show it
    board = Board(args.sfen)
    print(board)
    print()

    # Prepare the specified model and evaluate the board.
    # The value is from Black's perspective, and the policy is normalized so that the
    # probabilities of the legal moves sum to 1
    with open_processor(args.model, gpus=args.gpus) as processor:
        value, remaining_turns, policy_moves = processor.native.predict(board.native)

    # Show the next turn
    print(f'Next color: {get_color_name(board.get_color())}')
    print()

    # Show the value from Black's perspective and the predicted moves remaining until the end
    print(f'Value: {value:.2f}')
    print(f'Remaining turns: {remaining_turns:.1f}')
    print()

    # Convert the move codes to move strings in USI format
    moves: List[Tuple[str, float]] = []

    for move_code, policy_value in policy_moves:
        src, dst, promote = parse_move16(move_code)
        moves.append((usi_move_to_string(src, dst, promote), policy_value))

    # Sort the candidate moves in descending order of policy value and show them
    moves.sort(key=lambda x: -x[1])

    print('Policy:')
    for move_string, policy_value in moves:
        print(f'{move_string} : {policy_value:.2f}')


if __name__ == '__main__':
    main()
