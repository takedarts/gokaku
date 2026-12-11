# Specification of the Deep Learning Model for Board Evaluation

## Inputs to the Deep Learning Model
On Black's turn, the board information is input as is; on White's turn, the board information is rotated 180 degrees before input.
- Board information (83x9x9): information for each square (scanned column by column from the top right)
  - 0: Empty square (1)
  - 1-34: Pieces of the side to move (34)
    - 1-14: Kind of the piece on each square (14)
    - 15-28: Kinds of the pieces attacking each square (14)
    - 29-34: Number of attacks (6)
  - 35-68: Pieces of the other side (34)
    - 35-48: Kind of the piece on each square (14)
    - 49-62: Kinds of the pieces attacking each square (14)
    - 63-68: Number of attacks (6)
  - 69-77: Rank 1 to rank 9 (9)
  - 78-82: File number from the edge (file 1 to file 5) (5)
- Game information (93)
  - 0-37: Hand pieces of the side to move (38)
    - 0-17: Pawn (1 to 18) (18)
    - 18-21: Lance (1 to 4) (4)
    - 22-25: Knight (1 to 4) (4)
    - 26-29: Silver (1 to 4) (4)
    - 30-31: Rook (1 to 2) (2)
    - 32-33: Bishop (1 to 2) (2)
    - 34-37: Gold (1 to 4) (4)
  - 38-75: Hand pieces of the other side (38)
    - 38-55: Pawn (1 to 18) (18)
    - 56-59: Lance (1 to 4) (4)
    - 60-63: Knight (1 to 4) (4)
    - 64-67: Silver (1 to 4) (4)
    - 68-69: Rook (1 to 2) (2)
    - 70-71: Bishop (1 to 2) (2)
    - 72-75: Gold (1 to 4) (4)
  - 76: Check (0: not in check, 1: in check) (1)
  - 77: Points the side to move needs for a nyugyoku declaration ((points - 27.5) / 10) (1)
  - 78: Points the other side needs for a nyugyoku declaration ((points - 27.5) / 10) (1)
  - 79: Total points of all pieces of the side to move ((points - 27.5) / 10) (1)
  - 80: Total points of all pieces of the other side ((points - 27.5) / 10) (1)
  - 81: Moves remaining until a draw (min(max(moves / 50, 0), 1.0)) (1)
  - 82-92: Zero padding (reserved)

## Outputs from the Deep Learning Model
- Policy (82x9x9)
  - Move probabilities (piece kind x move direction)
- Reply (82x9x9)
  - Move probabilities of the opponent's next move
- Value (9)
  - Winning rate (1)
  - Confidence of the game result (1)
  - Moves until the end of the game (moves until checkmate / 100) (1)
  - Reason for the end of the game (White checkmated, Black checkmated, Black nyugyoku, White nyugyoku, sennichite, maximum moves) (6)

## Piece Kinds x Move Directions Used in the Policy (82)
- Pawn (2): 0: up, 1: drop
- Lance (2): 0: up, 1: drop
- Knight (3): 0: knight right, 1: knight left, 2: drop
- Silver (6): 0: up, 1: up-right, 2: up-left, 3: down-right, 4: down-left, 5: drop
- Bishop (5): 0: up-right, 1: up-left, 2: down-right, 3: down-left, 4: drop
- Rook (5): 0: up, 1: down, 2: right, 3: left, 4: drop
- Gold (7): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: drop
- King (8): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: down-right, 7: down-left
- Promoted pawn (6): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left
- Promoted lance (6): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left
- Promoted knight (8): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: knight right, 7: knight left
- Promoted silver (8): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: down-right, 7: down-left
- Horse (8): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: down-right, 7: down-left
- Dragon (8): 0: up, 1: down, 2: right, 3: left, 4: up-right, 5: up-left, 6: down-right, 7: down-left
