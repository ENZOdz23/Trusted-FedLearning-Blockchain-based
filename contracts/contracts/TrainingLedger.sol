// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.28;

import {ParticipantRegistry} from "./ParticipantRegistry.sol";

/// @title TrainingLedger
/// @notice Algorithm-agnostic record of tasks, rounds, commitments, verdicts and credits.
/// @dev Adapted from the flchain architecture (Appendix A). The chain never runs ML or
///      verification code: hashes are opaque here. Additions: a per-task violation limit
///      that bars repeat offenders from new rounds, and a CreditsChanged event.
///
///      Round life cycle: None -> Open -> Locked -> Judged -> Finalized.
///      Ordering gives the security property: commit, then lock, then judge.
contract TrainingLedger {
    enum RoundStatus { None, Open, Locked, Judged, Finalized }
    enum Outcome { Pending, Accepted, Excluded, Violation, Absent }

    struct Task {
        address owner;          // task owner / coordinator
        address verifier;       // judges submissions; never a trainer of this task
        bytes32 specHash;       // SHA-256 of the canonical task spec
        bytes32 modelHash;      // current global model
        uint32 numRounds;
        uint32 finalizedRounds;
        uint32 reward;          // credits for an ACCEPTED update
        uint32 penalty;         // credits removed for a VIOLATION
        uint32 maxViolations;   // trainers with this many violations are barred (0 = no limit)
    }

    struct Round {
        RoundStatus status;
        uint64 commitDeadline;
        uint32 commitCount;
        bytes32 baseModelHash;
        address[] participants;
    }

    struct Commitment {
        bytes32 updateHash;     // hash of the update the trainer committed to
        bytes32 proofRoot;      // zero when the verification method has no proof
    }

    struct Verdict {
        address trainer;
        Outcome outcome;
        bytes32 evidenceHash;   // hash of the off-chain evidence record (required for VIOLATION)
    }

    ParticipantRegistry public immutable registry;
    uint256 public taskCount;
    mapping(uint256 => Task) public tasks;
    mapping(uint256 => mapping(uint32 => Round)) private rounds;
    mapping(uint256 => mapping(uint32 => mapping(address => bool))) public assigned;
    mapping(uint256 => mapping(uint32 => mapping(address => Commitment))) public commitments;
    mapping(uint256 => mapping(uint32 => mapping(address => Outcome))) public outcomes;
    mapping(address => int256) public credits;      // non-transferable: no transfer function exists
    mapping(address => uint32) public violations;

    event TaskCreated(uint256 indexed taskId, address indexed owner, address verifier,
                      bytes32 specHash, bytes32 initialModelHash);
    event RoundOpened(uint256 indexed taskId, uint32 indexed round, bytes32 baseModelHash,
                      address[] participants, uint64 commitDeadline);
    event UpdateCommitted(uint256 indexed taskId, uint32 indexed round, address indexed trainer,
                          bytes32 updateHash, bytes32 proofRoot);
    event RoundLocked(uint256 indexed taskId, uint32 indexed round, uint32 commitCount);
    event VerdictRecorded(uint256 indexed taskId, uint32 indexed round, address indexed trainer,
                          Outcome outcome, bytes32 evidenceHash);
    event CreditsChanged(address indexed trainer, int256 delta, int256 total);
    event RoundFinalized(uint256 indexed taskId, uint32 indexed round, bytes32 resultModelHash);

    error Unauthorized();
    error BadState();
    error BadInput();
    error Barred(address trainer);

    constructor(ParticipantRegistry _registry) {
        registry = _registry;
    }

    // ------------------------------------------------------------------ tasks

    function createTask(
        address verifier,
        bytes32 specHash,
        bytes32 initialModelHash,
        uint32 numRounds,
        uint32 reward,
        uint32 penalty,
        uint32 maxViolations
    ) external returns (uint256 taskId) {
        if (!registry.hasRole(msg.sender, registry.TASK_OWNER())) revert Unauthorized();
        if (!registry.hasRole(verifier, registry.VERIFIER())) revert BadInput();
        if (numRounds == 0 || specHash == bytes32(0) || initialModelHash == bytes32(0)) revert BadInput();
        taskId = ++taskCount;
        tasks[taskId] = Task(msg.sender, verifier, specHash, initialModelHash,
                             numRounds, 0, reward, penalty, maxViolations);
        emit TaskCreated(taskId, msg.sender, verifier, specHash, initialModelHash);
    }

    // ----------------------------------------------------------------- rounds

    /// @notice Opens the next round for the given trainers.
    function openRound(uint256 taskId, address[] calldata participants_, uint64 commitWindow) external {
        Task storage t = tasks[taskId];
        _onlyActiveOwner(t);
        uint32 r = t.finalizedRounds + 1;
        Round storage rd = rounds[taskId][r];
        if (rd.status != RoundStatus.None || r > t.numRounds) revert BadState();
        if (participants_.length == 0 || commitWindow == 0) revert BadInput();
        uint8 trainerRole = registry.TRAINER();
        for (uint256 i; i < participants_.length; ++i) {
            address p = participants_[i];
            // A verifier never judges its own update; no duplicates; active trainers only.
            if (p == t.verifier || assigned[taskId][r][p] || !registry.hasRole(p, trainerRole)) revert BadInput();
            if (t.maxViolations != 0 && violations[p] >= t.maxViolations) revert Barred(p);
            assigned[taskId][r][p] = true;
        }
        rd.status = RoundStatus.Open;
        rd.commitDeadline = uint64(block.timestamp) + commitWindow;
        rd.baseModelHash = t.modelHash;
        rd.participants = participants_;
        emit RoundOpened(taskId, r, t.modelHash, participants_, rd.commitDeadline);
    }

    /// @notice A trainer binds itself to its update, signed with its own key.
    function commitUpdate(uint256 taskId, uint32 round, bytes32 updateHash, bytes32 proofRoot) external {
        Round storage rd = rounds[taskId][round];
        if (rd.status != RoundStatus.Open || block.timestamp > rd.commitDeadline) revert BadState();
        if (!assigned[taskId][round][msg.sender] || !registry.hasRole(msg.sender, registry.TRAINER())) {
            revert Unauthorized();
        }
        if (updateHash == bytes32(0)) revert BadInput();
        if (commitments[taskId][round][msg.sender].updateHash != bytes32(0)) revert BadState();
        commitments[taskId][round][msg.sender] = Commitment(updateHash, proofRoot);
        ++rd.commitCount;
        emit UpdateCommitted(taskId, round, msg.sender, updateHash, proofRoot);
    }

    /// @notice Freezes commitments. Verification challenges must be drawn after this call.
    function lockRound(uint256 taskId, uint32 round) external {
        _onlyActiveOwner(tasks[taskId]);
        Round storage rd = rounds[taskId][round];
        if (rd.status != RoundStatus.Open) revert BadState();
        // The owner cannot cut off slow trainers before the deadline they were promised.
        if (rd.commitCount < rd.participants.length && block.timestamp <= rd.commitDeadline) revert BadState();
        rd.status = RoundStatus.Locked;
        emit RoundLocked(taskId, round, rd.commitCount);
    }

    /// @notice One verdict per assigned participant, in a single transaction.
    function recordVerdicts(uint256 taskId, uint32 round, Verdict[] calldata verdicts) external {
        Task storage t = tasks[taskId];
        if (msg.sender != t.verifier || !registry.hasRole(msg.sender, registry.VERIFIER())) revert Unauthorized();
        Round storage rd = rounds[taskId][round];
        if (rd.status != RoundStatus.Locked) revert BadState();
        if (verdicts.length != rd.participants.length) revert BadInput();
        for (uint256 i; i < verdicts.length; ++i) {
            Verdict calldata v = verdicts[i];
            if (!assigned[taskId][round][v.trainer] || outcomes[taskId][round][v.trainer] != Outcome.Pending) {
                revert BadInput();
            }
            bool committed = commitments[taskId][round][v.trainer].updateHash != bytes32(0);
            // ABSENT if and only if nothing was committed.
            if (v.outcome == Outcome.Pending || committed == (v.outcome == Outcome.Absent)) revert BadInput();
            if (v.outcome == Outcome.Accepted) {
                _changeCredits(v.trainer, int256(uint256(t.reward)));
            } else if (v.outcome == Outcome.Violation) {
                // No penalty without evidence that a third party can re-check.
                if (v.evidenceHash == bytes32(0)) revert BadInput();
                _changeCredits(v.trainer, -int256(uint256(t.penalty)));
                ++violations[v.trainer];
            }
            outcomes[taskId][round][v.trainer] = v.outcome;
            emit VerdictRecorded(taskId, round, v.trainer, v.outcome, v.evidenceHash);
        }
        rd.status = RoundStatus.Judged;
    }

    /// @notice Publishes the new global model hash and closes the round.
    function finalizeRound(uint256 taskId, uint32 round, bytes32 resultModelHash) external {
        Task storage t = tasks[taskId];
        _onlyActiveOwner(t);
        Round storage rd = rounds[taskId][round];
        if (rd.status != RoundStatus.Judged) revert BadState();
        if (resultModelHash == bytes32(0)) revert BadInput();
        rd.status = RoundStatus.Finalized;
        t.modelHash = resultModelHash;
        t.finalizedRounds = round;
        emit RoundFinalized(taskId, round, resultModelHash);
    }

    // ------------------------------------------------------------------ reads

    function getRound(uint256 taskId, uint32 round) external view returns (Round memory) {
        return rounds[taskId][round];
    }

    function isBarred(uint256 taskId, address trainer) external view returns (bool) {
        uint32 limit = tasks[taskId].maxViolations;
        return limit != 0 && violations[trainer] >= limit;
    }

    // --------------------------------------------------------------- internal

    function _onlyActiveOwner(Task storage t) private view {
        if (msg.sender != t.owner || !registry.hasRole(msg.sender, registry.TASK_OWNER())) revert Unauthorized();
    }

    function _changeCredits(address trainer, int256 delta) private {
        credits[trainer] += delta;
        emit CreditsChanged(trainer, delta, credits[trainer]);
    }
}
