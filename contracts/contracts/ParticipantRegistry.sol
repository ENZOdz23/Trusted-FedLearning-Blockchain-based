// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

/// @title ParticipantRegistry
/// @notice Consortium membership. Only the admin adds, suspends or re-roles members.
/// @dev Roles are a bit mask, so one institution can hold several roles.
contract ParticipantRegistry {
    uint8 public constant TRAINER = 1;
    uint8 public constant VERIFIER = 2;
    uint8 public constant TASK_OWNER = 4;

    address public immutable admin;

    struct Participant {
        uint8 roles;   // bit mask of TRAINER, VERIFIER, TASK_OWNER
        bool active;   // false = suspended
        string org;    // human-readable organisation name
    }

    mapping(address => Participant) public participants;
    address[] private members;
    mapping(address => bool) private known;

    event ParticipantSet(address indexed account, uint8 roles, bool active, string org);

    error NotAdmin();
    error BadInput();

    constructor() {
        admin = msg.sender;
    }

    /// @notice Add a member, change its roles, or suspend it (active = false).
    function setParticipant(address account, uint8 roles, bool active, string calldata org) external {
        if (msg.sender != admin) revert NotAdmin();
        if (account == address(0) || roles > (TRAINER | VERIFIER | TASK_OWNER)) revert BadInput();
        participants[account] = Participant(roles, active, org);
        if (!known[account]) {
            known[account] = true;
            members.push(account);
        }
        emit ParticipantSet(account, roles, active, org);
    }

    /// @notice True if `account` is active and holds `role`.
    function hasRole(address account, uint8 role) external view returns (bool) {
        Participant storage p = participants[account];
        return p.active && (p.roles & role) != 0;
    }

    /// @notice Every address ever registered (for the dashboard).
    function allMembers() external view returns (address[] memory) {
        return members;
    }
}
