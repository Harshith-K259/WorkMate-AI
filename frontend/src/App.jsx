import { useEffect, useState } from 'react'
import {
  LayoutDashboard,
  BookOpen,
  Brain,
  Target,
  TrendingUp,
  Search,
  Bell,
  ChevronRight,
  CheckCircle2,
  Play,
  MessageCircle,
  Send,
  X,
  Menu,
  Sparkles,
  GraduationCap,
  Flame,
  Award,
  ArrowUpRight,
  RefreshCw,
  Lock,
  AlertCircle,
  BarChart3,
  FileText,
  ClipboardCheck,
  Clock3,
  Lightbulb,
  ListChecks,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'
import './Practice.css'

const API_URL = 'http://127.0.0.1:8000/api'
const EMPLOYEE_ID = 1

const navigation = [
  { label: 'Overview', icon: LayoutDashboard },
  { label: 'AI Mentor', icon: Brain },
  { label: 'Learning Paths', icon: BookOpen },
  { label: 'Practice', icon: Target },
  { label: 'My Progress', icon: TrendingUp },
]

const activities = [
  {
    title: 'Python Variables & Data Types',
    description: 'Learning module',
    time: 'Recently',
    icon: BookOpen,
    color: 'purple',
  },
  {
    title: 'Machine Learning Fundamentals',
    description: 'Learning path available',
    time: 'Recently',
    icon: Brain,
    color: 'blue',
  },
  {
    title: 'Practice session completed',
    description: 'Knowledge assessment',
    time: 'Recently',
    icon: CheckCircle2,
    color: 'green',
  },
]

function getStatusClass(status) {
  const normalized = String(status || '').toLowerCase()

  if (normalized === 'completed' || normalized === 'evaluated') {
    return 'status-completed'
  }

  if (normalized === 'in progress' || normalized === 'pending') {
    return 'status-in-progress'
  }

  if (normalized === 'ready to start') return 'status-ready'
  if (normalized === 'locked') return 'status-locked'
  if (normalized.includes('blocked')) return 'status-blocked'

  return 'status-neutral'
}

function StatusBadge({ status }) {
  return (
    <span className={`path-status ${getStatusClass(status)}`}>
      {status || 'Unknown'}
    </span>
  )
}

function formatScore(score) {
  if (score === null || score === undefined) return 'Not available'
  return `${Number(score).toFixed(1)}%`
}

function formatDate(value) {
  if (!value) return 'Date unavailable'

  const date = new Date(value.replace(' ', 'T'))

  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleString()
}

function LearningPathCard({ path, onStartLearning, generatingObjectiveId, objectiveActionMessage }) {
  const [expanded, setExpanded] = useState(true)

  const objectives = path.objectives || []
  const completedCount = objectives.filter(
    (objective) => objective.status === 'Completed'
  ).length

  const progressPercentage = objectives.length
    ? Math.round((completedCount / objectives.length) * 100)
    : 0

  const recommended = path.recommended_next_objective

  return (
    <section className="panel path-card">
      <div className="path-card-header">
        <div className="path-skill-icon">
          {path.skill_name.toLowerCase().includes('python') ? (
            <span>Py</span>
          ) : (
            <Brain size={23} />
          )}
        </div>

        <div className="path-skill-info">
          <h2>{path.skill_name}</h2>
          <p>
            {path.total_objectives} learning objectives
            {path.matched_goals?.length > 0 &&
              ` · Goal: ${path.matched_goals.join(', ')}`}
          </p>
        </div>

        <button
          className="path-expand-button"
          onClick={() => setExpanded((previous) => !previous)}
          aria-label={expanded ? 'Collapse learning path' : 'Expand learning path'}
        >
          <ChevronRight
            size={20}
            className={expanded ? 'chevron-expanded' : ''}
          />
        </button>
      </div>

      <div className="path-progress-area">
        <div className="path-progress-labels">
          <span>Learning completion</span>
          <strong>{completedCount}/{objectives.length} completed</strong>
        </div>
        <div className="progress-track path-progress-track">
          <div
            className="progress-fill path-progress-fill"
            style={{ width: `${progressPercentage}%` }}
          />
        </div>
      </div>

      {recommended && (
        <div className="recommended-objective">
          <div className="recommended-icon">
            <Target size={19} />
          </div>
          <div className="recommended-content">
            <span className="section-kicker">RECOMMENDED NEXT OBJECTIVE</span>
            <strong>{recommended.objective_name}</strong>
            <p>
              {recommended.learning_status}
              {' · '}
              {recommended.difficulty_level}
            </p>
          </div>
          <StatusBadge status={recommended.learning_status} />

          {['Ready to Start', 'In Progress'].includes(recommended.learning_status) && (
            <button
              type="button"
              className="start-learning-button"
              onClick={() => onStartLearning(recommended)}
              disabled={generatingObjectiveId !== null}
            >
              {Number(generatingObjectiveId) === Number(recommended.objective_id)
                ? 'Opening...'
                : 'Start Learning'}
            </button>
          )}
        </div>
      )}

      {expanded && (
        <div className="objective-list">
          {objectives.map((objective) => {
            const evidence = objective.assessment_evidence || {}

            return (
              <article
                className="objective-item"
                key={objective.objective_id}
              >
                <div className="objective-sequence">
                  {objective.status === 'Completed' ? (
                    <CheckCircle2 size={19} />
                  ) : objective.status === 'Locked' ? (
                    <Lock size={17} />
                  ) : (
                    <span>{objective.sequence}</span>
                  )}
                </div>

                <div className="objective-main">
                  <div className="objective-title-row">
                    <h3>{objective.objective_name}</h3>
                    <StatusBadge status={objective.status} />
                  </div>

                  <p className="objective-description">
                    {objective.description}
                  </p>

                  <div className="objective-meta">
                    <span>{objective.difficulty_level}</span>
                    {objective.prerequisites?.length > 0 && (
                      <span>
                        Prerequisites: {objective.prerequisites.join(', ')}
                      </span>
                    )}
                  </div>

                  {objective.incomplete_prerequisites?.length > 0 && (
                    <div className="prerequisite-warning">
                      <Lock size={14} />
                      Complete objective(s) {objective.incomplete_prerequisites.join(', ')} first.
                    </div>
                  )}

                  <details className="assessment-details">
                    <summary>
                      <BarChart3 size={14} />
                      Assessment evidence
                      <span>{evidence.status || 'Not evaluated'}</span>
                    </summary>

                    <div className="assessment-evidence-grid">
                      <div>
                        <span>Assessment status</span>
                        <strong>{evidence.status || 'Not evaluated'}</strong>
                      </div>
                      <div>
                        <span>Proficiency</span>
                        <strong>
                          {evidence.proficiency_level || 'Not evaluated'}
                        </strong>
                      </div>
                      <div>
                        <span>Average score</span>
                        <strong>{formatScore(evidence.average_score)}</strong>
                      </div>
                      <div>
                        <span>Questions attempted</span>
                        <strong>
                          {evidence.attempted_question_count ?? 0}/
                          {evidence.mapped_question_count ?? 0}
                        </strong>
                      </div>
                      <div>
                        <span>Additional questions needed</span>
                        <strong>
                          {evidence.additional_questions_needed ?? 0}
                        </strong>
                      </div>
                    </div>

                    <div className="recommendation-text">
                      <strong>Learning recommendation</strong>
                      <p>{objective.learning_recommendation}</p>
                    </div>

                    <div className="recommendation-text">
                      <strong>Assessment recommendation</strong>
                      <p>{objective.assessment_recommendation}</p>
                    </div>
                  </details>
                </div>
              </article>
            )
          })}
        </div>
      )}

      <div className="path-card-footer">
        <span>{path.message}</span>
      </div>

      {objectiveActionMessage && recommended && (
        <p className="objective-action-message" role="status">
          {objectiveActionMessage}
        </p>
      )}
    </section>
  )
}

// --------------------------------------------------
// PRACTICE FEEDBACK
// --------------------------------------------------

function FeedbackView({ feedback }) {
  if (!feedback) {
    return <p className="practice-muted">No feedback available.</p>
  }

  if (typeof feedback === 'string') {
    return <p className="feedback-text">{feedback}</p>
  }

  if (typeof feedback !== 'object') {
    return null
  }

  const generalFeedback =
    feedback.feedback ||
    feedback.overall_feedback ||
    feedback.summary

  const strengths = feedback.strengths || []
  const improvements =
    feedback.areas_to_improve ||
    feedback.improvements ||
    []

  const criteria =
    feedback.criterion_scores ||
    feedback.criteria ||
    []

  return (
    <div className="feedback-content">
      {generalFeedback && (
        <p className="feedback-text">{generalFeedback}</p>
      )}

      {strengths.length > 0 && (
        <div className="feedback-group">
          <h4><CheckCircle2 size={15} /> What you did well</h4>
          <ul>
            {strengths.map((item, index) => (
              <li key={index}>
                {typeof item === 'string' ? item : item.description || item.text}
              </li>
            ))}
          </ul>
        </div>
      )}

      {improvements.length > 0 && (
        <div className="feedback-group">
          <h4><Lightbulb size={15} /> Areas to improve</h4>
          <ul>
            {improvements.map((item, index) => (
              <li key={index}>
                {typeof item === 'string' ? item : item.description || item.text}
              </li>
            ))}
          </ul>
        </div>
      )}

      {criteria.length > 0 && (
        <details className="criterion-details">
          <summary>
            <ListChecks size={15} />
            View criterion-level evaluation
          </summary>

          <div className="criterion-list">
            {criteria.map((criterion, index) => (
              <div className="criterion-item" key={index}>
                <div className="criterion-heading">
                  <strong>
                    {criterion.criterion || criterion.name || `Criterion ${index + 1}`}
                  </strong>
                  {criterion.score !== undefined && (
                    <span>
                      {criterion.score}
                      {criterion.max_score !== undefined
                        ? ` / ${criterion.max_score}`
                        : ''}
                    </span>
                  )}
                </div>

                {criterion.feedback && <p>{criterion.feedback}</p>}
                {criterion.evidence_quote && (
                  <blockquote>{criterion.evidence_quote}</blockquote>
                )}
              </div>
            ))}
          </div>
        </details>
      )}

      {!generalFeedback &&
        strengths.length === 0 &&
        improvements.length === 0 &&
        criteria.length === 0 && (
          <p className="practice-muted">
            Evaluation completed. No additional feedback was returned.
          </p>
        )}
    </div>
  )
}

// --------------------------------------------------
// PRACTICE PAGE
// --------------------------------------------------

function PracticePage({
  activities,
  selectedActivity,
  activityDetail,
  attempts,
  summary,
  loading,
  detailLoading,
  error,
  selectedQuestionIndex,
  setSelectedQuestionIndex,
  answer,
  setAnswer,
  submitting,
  evaluatingAttemptId,
  onSelectActivity,
  onSubmitAnswer,
  onEvaluate,
  onRefresh,
}) {
  const lesson = activityDetail?.activity || {}
  const questions = lesson.practice_questions || []

  const selectedQuestion = questions[selectedQuestionIndex]

  const questionAttempts = attempts.filter(
    (attempt) => Number(attempt.question_index) === selectedQuestionIndex + 1
  )

  const pendingAttempts = questionAttempts.filter(
    (attempt) =>
      String(attempt.evaluation_status || '').toLowerCase() === 'pending'
  )

  const evaluatedAttempts = questionAttempts.filter(
    (attempt) =>
      String(attempt.evaluation_status || '').toLowerCase() === 'evaluated'
  )

  const recentAttempts = [...questionAttempts].reverse().slice(0, 6)

  if (loading) {
    return (
      <div className="dashboard practice-page">
        <div className="panel loading-panel">
          <RefreshCw size={24} className="refresh-spinning" />
          <h2>Loading your practice workspace</h2>
          <p>Retrieving your saved learning activities and practice history...</p>
        </div>
      </div>
    )
  }

  return (
    <div className="dashboard practice-page">
      <section className="welcome-section">
        <div>
          <div className="eyebrow">
            <Target size={15} />
            LEARN BY DOING
          </div>
          <h1>Practice & Evaluation</h1>
          <p>
            Strengthen your understanding with guided lessons,
            practical questions and evidence-based AI evaluation.
          </p>
        </div>

        <button
          className="mentor-primary refresh-button"
          onClick={onRefresh}
          disabled={detailLoading}
        >
          <RefreshCw
            size={16}
            className={detailLoading ? 'refresh-spinning' : ''}
          />
          Refresh practice
        </button>
      </section>

      <section className="practice-stats-grid">
        <div className="practice-stat-card">
          <div className="practice-stat-icon purple">
            <ClipboardCheck size={20} />
          </div>
          <span>Total attempts</span>
          <strong>{summary?.total_attempts ?? 0}</strong>
          <small>All submitted answers</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon orange">
            <Clock3 size={20} />
          </div>
          <span>Pending evaluation</span>
          <strong>{summary?.pending_attempts ?? 0}</strong>
          <small>Awaiting your evaluation request</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon green">
            <CheckCircle2 size={20} />
          </div>
          <span>Evaluated attempts</span>
          <strong>{summary?.evaluated_attempts ?? 0}</strong>
          <small>Completed evaluations</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon blue">
            <BookOpen size={20} />
          </div>
          <span>Activities practiced</span>
          <strong>{summary?.activities_practiced ?? 0}</strong>
          <small>Learning activities with attempts</small>
        </div>
      </section>

      {error && (
        <div className="panel practice-error">
          <AlertCircle size={19} />
          <div>
            <strong>Practice workspace issue</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      <section className="practice-layout">
        <aside className="panel practice-activity-panel">
          <div className="practice-panel-heading">
            <div>
              <span className="section-kicker">YOUR CONTENT</span>
              <h2>Learning activities</h2>
            </div>
            <span className="practice-count">{activities.length}</span>
          </div>

          {activities.length === 0 ? (
            <div className="practice-empty">
              <BookOpen size={25} />
              <h3>No saved activities</h3>
              <p>
                Your learning activities will appear here when they
                are available.
              </p>
            </div>
          ) : (
            <div className="practice-activity-list">
              {activities.map((activity) => (
                <button
                  key={activity.activity_id}
                  className={`practice-activity-option ${
                    selectedActivity?.activity_id === activity.activity_id
                      ? 'selected'
                      : ''
                  }`}
                  onClick={() => onSelectActivity(activity.activity_id)}
                >
                  <div className="practice-option-icon">
                    {Number(activity.skill_id) === 2 ? (
                      <Brain size={19} />
                    ) : (
                      <BookOpen size={19} />
                    )}
                  </div>

                  <div className="practice-option-content">
                    <strong>{activity.title}</strong>
                    <span>
                      {activity.action_code?.replaceAll('_', ' ') ||
                        'Learning activity'}
                    </span>
                    <StatusBadge status={activity.activity_status} />
                  </div>

                  <ChevronRight size={17} />
                </button>
              ))}
            </div>
          )}

          <p className="practice-sidebar-note">
            Showing the latest saved activity for each learning objective.
          </p>
        </aside>

        <div className="practice-main-column">
          {!selectedActivity && (
            <div className="panel practice-empty-main">
              <Target size={30} />
              <h2>Select a learning activity</h2>
              <p>Choose an activity to view its lesson and practice questions.</p>
            </div>
          )}

          {selectedActivity && detailLoading && (
            <div className="panel loading-panel">
              <RefreshCw size={22} className="refresh-spinning" />
              <h2>Loading lesson</h2>
              <p>Retrieving the selected learning activity...</p>
            </div>
          )}

          {selectedActivity && !detailLoading && activityDetail && (
            <>
              <section className="panel practice-lesson-panel">
                <div className="practice-lesson-heading">
                  <div className="practice-lesson-icon">
                    <GraduationCap size={23} />
                  </div>
                  <div>
                    <span className="section-kicker">LEARNING MODULE</span>
                    <h2>{lesson.title || selectedActivity.title}</h2>
                    <p>
                      Activity #{activityDetail.activity_id}
                      {' · '}
                      {selectedActivity.action_code?.replaceAll('_', ' ')}
                    </p>
                  </div>
                </div>

                <div className="lesson-section">
                  <h3><FileText size={17} /> Lesson</h3>
                  <p className="lesson-paragraph">
                    {lesson.lesson || 'Lesson content is not available.'}
                  </p>
                </div>

                {lesson.key_concepts?.length > 0 && (
                  <div className="lesson-section">
                    <h3><Lightbulb size={17} /> Key concepts</h3>
                    <ul className="lesson-list">
                      {lesson.key_concepts.map((concept, index) => (
                        <li key={index}>{concept}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {lesson.worked_examples?.length > 0 && (
                  <div className="lesson-section">
                    <h3><BookOpen size={17} /> Worked examples</h3>
                    <div className="worked-example-list">
                      {lesson.worked_examples.map((example, index) => (
                        <div className="worked-example" key={index}>
                          <span>EXAMPLE {index + 1}</span>
                          <p>{example}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {lesson.recap?.length > 0 && (
                  <div className="lesson-recap">
                    <h3><CheckCircle2 size={17} /> Lesson recap</h3>
                    <ul>
                      {lesson.recap.map((item, index) => (
                        <li key={index}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </section>

              <section className="panel practice-question-panel">
                <div className="practice-panel-heading">
                  <div>
                    <span className="section-kicker">CHECK YOUR UNDERSTANDING</span>
                    <h2>Practice questions</h2>
                    <p>
                      Answer in your own words. Your answer will be evaluated
                      against the learning criteria.
                    </p>
                  </div>
                  <span className="practice-count">
                    {questions.length} questions
                  </span>
                </div>

                {questions.length === 0 ? (
                  <p className="practice-muted">
                    No practice questions are available for this activity.
                  </p>
                ) : (
                  <>
                    <div className="question-selector">
                      {questions.map((item, index) => (
                        <button
                          key={index}
                          className={
                            selectedQuestionIndex === index ? 'active' : ''
                          }
                          onClick={() => {
                            setSelectedQuestionIndex(index)
                            setAnswer('')
                          }}
                        >
                          Question {index + 1}
                        </button>
                      ))}
                    </div>

                    <div className="selected-question">
                      <span>QUESTION {selectedQuestionIndex + 1}</span>
                      <h3>
                        {typeof selectedQuestion === 'string'
                          ? selectedQuestion
                          : selectedQuestion?.question}
                      </h3>
                    </div>

                    <form
                      className="practice-answer-form"
                      onSubmit={onSubmitAnswer}
                    >
                      <label htmlFor="practice-answer">
                        Your answer
                      </label>
                      <textarea
                        id="practice-answer"
                        value={answer}
                        onChange={(event) => setAnswer(event.target.value)}
                        placeholder="Explain your understanding in your own words..."
                        rows={6}
                        maxLength={10000}
                      />
                      <div className="answer-form-footer">
                        <span>{answer.length}/10000 characters</span>
                        <button
                          type="submit"
                          className="mentor-primary"
                          disabled={submitting || !answer.trim()}
                        >
                          {submitting ? (
                            <>
                              <RefreshCw size={16} className="refresh-spinning" />
                              Saving answer...
                            </>
                          ) : (
                            <>
                              <Send size={16} />
                              Submit answer
                            </>
                          )}
                        </button>
                      </div>
                    </form>

                    <div className="attempt-section">
                      <div className="attempt-section-heading">
                        <div>
                          <span className="section-kicker">YOUR RESPONSES</span>
                          <h3>Question attempt history</h3>
                        </div>
                        <span>{questionAttempts.length} attempts</span>
                      </div>

                      {questionAttempts.length === 0 ? (
                        <p className="practice-muted">
                          You haven't submitted an answer to this question yet.
                        </p>
                      ) : (
                        <div className="attempt-list">
                          {recentAttempts.map((attempt) => {
                            const isPending =
                              String(attempt.evaluation_status || '')
                                .toLowerCase() === 'pending'

                            return (
                              <article
                                className="attempt-card"
                                key={attempt.attempt_id}
                              >
                                <div className="attempt-card-header">
                                  <div>
                                    <strong>
                                      Attempt #{attempt.attempt_id}
                                    </strong>
                                    <span>
                                      {formatDate(attempt.attempted_at)}
                                    </span>
                                  </div>

                                  <div className="attempt-status-area">
                                    {attempt.score !== null &&
                                      attempt.score !== undefined && (
                                        <strong className="attempt-score">
                                          {formatScore(attempt.score)}
                                        </strong>
                                      )}
                                    <StatusBadge
                                      status={attempt.evaluation_status}
                                    />
                                  </div>
                                </div>

                                <div className="attempt-answer">
                                  <span>YOUR ANSWER</span>
                                  <p>{attempt.employee_answer}</p>
                                </div>

                                {isPending ? (
                                  <button
                                    className="evaluate-button"
                                    onClick={() => onEvaluate(attempt.attempt_id)}
                                    disabled={
                                      evaluatingAttemptId !== null
                                    }
                                  >
                                    {evaluatingAttemptId === attempt.attempt_id ? (
                                      <>
                                        <RefreshCw
                                          size={15}
                                          className="refresh-spinning"
                                        />
                                        Evaluating...
                                      </>
                                    ) : (
                                      <>
                                        <Sparkles size={15} />
                                        Evaluate this answer
                                      </>
                                    )}
                                  </button>
                                ) : (
                                  <details className="attempt-feedback">
                                    <summary>
                                      <ClipboardCheck size={15} />
                                      View evaluation feedback
                                    </summary>
                                    <FeedbackView feedback={attempt.feedback} />
                                  </details>
                                )}
                              </article>
                            )
                          })}
                        </div>
                      )}

                      {pendingAttempts.length > 0 && (
                        <p className="pending-explanation">
                          {pendingAttempts.length} pending answer(s) for this
                          question. Evaluation is started only when you click
                          the evaluation button.
                        </p>
                      )}

                      {evaluatedAttempts.length > 0 && (
                        <p className="evaluated-explanation">
                          {evaluatedAttempts.length} answer(s) have completed
                          evaluation.
                        </p>
                      )}
                    </div>
                  </>
                )}
              </section>
            </>
          )}
        </div>
      </section>

      <footer className="dashboard-footer">
        <span>WorkMate AI · Practice with purpose.</span>
        <span>Understand. Apply. Improve.</span>
      </footer>
    </div>
  )
}

// --------------------------------------------------
// MY PROGRESS PAGE
// --------------------------------------------------

function ProgressPage({
  summary,
  learningData,
  attempts,
  loading,
  error,
  onRefresh,
}) {
  const learningPaths = learningData?.learning_paths || []

  const completedObjectives = learningPaths.reduce(
    (total, path) =>
      total +
      (path.objectives || []).filter(
        (objective) => objective.status === 'Completed'
      ).length,
    0
  )

  const totalObjectives = learningPaths.reduce(
    (total, path) => total + (path.objectives || []).length,
    0
  )

  const latestAttempts = [...attempts].reverse().slice(0, 8)

  return (
    <div className="dashboard progress-page">
      <section className="welcome-section">
        <div>
          <div className="eyebrow">
            <TrendingUp size={15} />
            YOUR LEARNING JOURNEY
          </div>
          <h1>My Progress</h1>
          <p>
            Review your learning completion, practice activity and
            evaluation history.
          </p>
        </div>

        <button
          className="mentor-primary refresh-button"
          onClick={onRefresh}
          disabled={loading}
        >
          <RefreshCw
            size={16}
            className={loading ? 'refresh-spinning' : ''}
          />
          Refresh progress
        </button>
      </section>

      {error && (
        <div className="panel practice-error">
          <AlertCircle size={19} />
          <p>{error}</p>
        </div>
      )}

      <section className="practice-stats-grid">
        <div className="practice-stat-card">
          <div className="practice-stat-icon purple">
            <ClipboardCheck size={20} />
          </div>
          <span>Total practice attempts</span>
          <strong>{summary?.total_attempts ?? 0}</strong>
          <small>Answers submitted</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon green">
            <CheckCircle2 size={20} />
          </div>
          <span>Evaluated attempts</span>
          <strong>{summary?.evaluated_attempts ?? 0}</strong>
          <small>AI evaluation completed</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon orange">
            <Clock3 size={20} />
          </div>
          <span>Pending attempts</span>
          <strong>{summary?.pending_attempts ?? 0}</strong>
          <small>Awaiting evaluation</small>
        </div>

        <div className="practice-stat-card">
          <div className="practice-stat-icon blue">
            <BookOpen size={20} />
          </div>
          <span>Completed objectives</span>
          <strong>{completedObjectives}/{totalObjectives}</strong>
          <small>Learning completion records</small>
        </div>
      </section>

      <section className="panel progress-learning-panel">
        <div className="practice-panel-heading">
          <div>
            <span className="section-kicker">LEARNING DEVELOPMENT</span>
            <h2>Objective completion</h2>
          </div>
          <span className="practice-count">
            {totalObjectives} objectives
          </span>
        </div>

        {!learningData ? (
          <p className="practice-muted">
            Learning path information is not available yet.
          </p>
        ) : (
          <div className="progress-path-list">
            {learningPaths.map((path) => {
              const objectives = path.objectives || []
              const completed = objectives.filter(
                (item) => item.status === 'Completed'
              ).length
              const percentage = objectives.length
                ? Math.round((completed / objectives.length) * 100)
                : 0

              return (
                <div className="progress-path-item" key={path.skill_id}>
                  <div className="progress-path-heading">
                    <strong>{path.skill_name}</strong>
                    <span>{completed}/{objectives.length} completed</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill path-progress-fill"
                      style={{ width: `${percentage}%` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        )}

        <p className="progress-note">
          Learning objective completion and assessment proficiency are tracked
          separately. A high assessment score does not automatically mark a
          learning objective as completed.
        </p>
      </section>

      <section className="panel progress-history-panel">
        <div className="practice-panel-heading">
          <div>
            <span className="section-kicker">RECENT PRACTICE</span>
            <h2>Latest attempts</h2>
          </div>
          <span className="practice-count">{attempts.length} loaded</span>
        </div>

        {latestAttempts.length === 0 ? (
          <div className="practice-empty">
            <Target size={26} />
            <h3>No practice attempts yet</h3>
            <p>Submit an answer in Practice to start building your history.</p>
          </div>
        ) : (
          <div className="progress-attempt-list">
            {latestAttempts.map((attempt) => (
              <div className="progress-attempt-row" key={attempt.attempt_id}>
                <div className="progress-attempt-icon">
                  {String(attempt.evaluation_status).toLowerCase() === 'evaluated'
                    ? <CheckCircle2 size={18} />
                    : <Clock3 size={18} />}
                </div>

                <div className="progress-attempt-info">
                  <strong>
                    {attempt.question_text || `Practice question ${attempt.question_index}`}
                  </strong>
                  <span>
                    Attempt #{attempt.attempt_id}
                    {' · '}
                    {formatDate(attempt.attempted_at)}
                  </span>
                </div>

                <div className="progress-attempt-result">
                  {attempt.score !== null && attempt.score !== undefined && (
                    <strong>{formatScore(attempt.score)}</strong>
                  )}
                  <StatusBadge status={attempt.evaluation_status} />
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <footer className="dashboard-footer">
        <span>WorkMate AI · Track your growth.</span>
        <span>Consistent learning builds lasting progress.</span>
      </footer>
    </div>
  )
}
// --------------------------------------------------
// MAIN APPLICATION
// --------------------------------------------------

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [mentorOpen, setMentorOpen] = useState(false)
  const [mobileMenu, setMobileMenu] = useState(false)
  const [search, setSearch] = useState('')
  const [question, setQuestion] = useState('')
  const [mentorMode, setMentorMode] = useState('company')

  // Each mentor mode maintains its own messages and API conversation history.
  const [mentorConversations, setMentorConversations] = useState({
    company: {
      messages: [],
      chatHistory: [],
    },
    technical: {
      messages: [],
      chatHistory: [],
    },
  })
  const [conversationsLoaded, setConversationsLoaded] = useState(false)
  const messages = mentorConversations[mentorMode].messages
  const chatHistory = mentorConversations[mentorMode].chatHistory

  const [loading, setLoading] = useState(false)

  const [learningData, setLearningData] = useState(null)
  const [learningLoading, setLearningLoading] = useState(false)
  const [learningError, setLearningError] = useState('')
  const [generatingObjectiveId, setGeneratingObjectiveId] = useState(null)
  const [objectiveActionMessage, setObjectiveActionMessage] = useState('')

  // Practice state
  const [practiceActivities, setPracticeActivities] = useState([])
  const [selectedActivityId, setSelectedActivityId] = useState(null)
  const [activityDetail, setActivityDetail] = useState(null)
  const [practiceAttempts, setPracticeAttempts] = useState([])
  const [practiceSummary, setPracticeSummary] = useState(null)
  const [practiceLoading, setPracticeLoading] = useState(false)
  const [practiceDetailLoading, setPracticeDetailLoading] = useState(false)
  const [practiceLoaded, setPracticeLoaded] = useState(false)
  const [practiceError, setPracticeError] = useState('')
  const [selectedQuestionIndex, setSelectedQuestionIndex] = useState(0)
  const [practiceAnswer, setPracticeAnswer] = useState('')
  const [practiceSubmitting, setPracticeSubmitting] = useState(false)
  const [evaluatingAttemptId, setEvaluatingAttemptId] = useState(null)

  // Progress state
  const [progressAttempts, setProgressAttempts] = useState([])
  const [progressLoading, setProgressLoading] = useState(false)
  const [progressError, setProgressError] = useState('')

  const fetchLearningPath = async () => {
    setLearningLoading(true)
    setLearningError('')

    try {
      const response = await fetch(
        `${API_URL}/employees/${EMPLOYEE_ID}/learning-path`
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail || 'Unable to retrieve learning paths.'
        )
      }

      if (result.status !== 'success' || !result.data) {
        throw new Error('The learning path response was invalid.')
      }

      setLearningData(result.data)
    } catch (error) {
      console.error('Learning path API error:', error)

      setLearningError(
        error.message.includes('Failed to fetch')
          ? 'Unable to connect to WorkMate AI. Check that the backend server is running.'
          : error.message
      )

    } finally {
      setLearningLoading(false)
    }
  }
  const loadConversationHistory = async () => {
    try {
      const modes = ['company', 'technical']

      const results = await Promise.all(
        modes.map(async (mode) => {
          const response = await fetch(
            `${API_URL}/employees/${EMPLOYEE_ID}/conversations/${mode}`
          )

          const result = await response.json()

          if (!response.ok) {
            throw new Error(
              result.detail || `Unable to load ${mode} conversation.`
            )
          }

          return { mode, messages: result.data?.messages || [] }
        })
      )

      setMentorConversations((previous) => {
        const updated = { ...previous }

        results.forEach(({ mode, messages }) => {
          updated[mode] = {
            messages: messages.map((item) => ({
              text: item.content,
              sender: item.role,
              sourcePages: item.metadata?.sourcePages || [],
              answerable: item.metadata?.answerable ?? null,
              status: item.metadata?.status,
              reason: item.metadata?.reason,
            })),
            chatHistory: messages.map((item) => ({
              role: item.role,
              content: item.content,
            })),
          }
        })

        return updated
      })
    } catch (error) {
      console.error('Conversation history loading error:', error)
    } finally {
      setConversationsLoaded(true)
    }
  }

  useEffect(() => {
    fetchLearningPath()
    loadConversationHistory()
  }, [])

  // --------------------------------------------------
  // PRACTICE API HELPERS
  // --------------------------------------------------

  const fetchPracticeSummary = async () => {
    const response = await fetch(
      `${API_URL}/employees/${EMPLOYEE_ID}/practice-summary`
    )

    const result = await response.json()

    if (!response.ok) {
      throw new Error(result.detail || 'Unable to retrieve practice summary.')
    }

    setPracticeSummary(result.data || null)
    return result.data
  }

  const loadPracticeActivity = async (activityId) => {
    setSelectedActivityId(activityId)
    setActivityDetail(null)
    setPracticeDetailLoading(true)
    setPracticeError('')

    try {
      const [activityResponse, attemptsResponse] = await Promise.all([
        fetch(
          `${API_URL}/employees/${EMPLOYEE_ID}/activities/${activityId}`
        ),
        fetch(
          `${API_URL}/employees/${EMPLOYEE_ID}/activities/${activityId}/attempts`
        ),
      ])

      const activityResult = await activityResponse.json()
      const attemptsResult = await attemptsResponse.json()

      if (!activityResponse.ok) {
        throw new Error(
          activityResult.detail || 'Unable to retrieve this activity.'
        )
      }

      if (!attemptsResponse.ok) {
        throw new Error(
          attemptsResult.detail || 'Unable to retrieve practice attempts.'
        )
      }

      setActivityDetail(activityResult.data)

      const returnedAttempts =
        attemptsResult.attempts ||
        attemptsResult.data?.attempts ||
        attemptsResult.data ||
        []

      setPracticeAttempts(
        Array.isArray(returnedAttempts) ? returnedAttempts : []
      )

      setSelectedQuestionIndex(
        Number(selectedActivityId) === Number(activityId)
          ? selectedQuestionIndex
          : 0
      )
      setPracticeAnswer('')
    } catch (error) {
      console.error('Practice activity API error:', error)
      setPracticeError(error.message)
    } finally {
      setPracticeDetailLoading(false)
    }
  }

  const fetchPracticeData = async (preferredActivityId = null) => {
    setPracticeLoading(true)
    setPracticeError('')

    try {
      const [activitiesResponse, summaryResponse] = await Promise.all([
        fetch(`${API_URL}/employees/${EMPLOYEE_ID}/activities`),
        fetch(`${API_URL}/employees/${EMPLOYEE_ID}/practice-summary`),
      ])

      const activitiesResult = await activitiesResponse.json()
      const summaryResult = await summaryResponse.json()

      if (!activitiesResponse.ok) {
        throw new Error(
          activitiesResult.detail || 'Unable to retrieve learning activities.'
        )
      }

      if (!summaryResponse.ok) {
        throw new Error(
          summaryResult.detail || 'Unable to retrieve practice summary.'
        )
      }

      const allActivities = activitiesResult.activities || []

      // Prefer the latest active activity for each objective.
      // Historical activity records remain unchanged in the database.
      const sortedActivities = [...allActivities].sort(
        (a, b) => Number(b.activity_id) - Number(a.activity_id)
      )

      const activeActivities = sortedActivities.filter(
        (item) =>
          String(item.activity_status || '').toLowerCase() === 'active'
      )

      const sourceActivities =
        activeActivities.length > 0
          ? activeActivities
          : sortedActivities

      const latestByObjective = new Map()

      sourceActivities.forEach((item) => {
        const key = item.objective_id ?? `activity-${item.activity_id}`

        if (!latestByObjective.has(key)) {
          latestByObjective.set(key, item)
        }
      })

      const latestActivities = Array.from(latestByObjective.values())

      setPracticeActivities(latestActivities)
      setPracticeSummary(summaryResult.data || null)
      setPracticeLoaded(true)

      const preferredActivity = preferredActivityId !== null
        ? latestActivities.find(
            (item) =>
              Number(item.activity_id) === Number(preferredActivityId)
          )
        : null

      const currentSelectionExists = latestActivities.some(
        (item) => item.activity_id === selectedActivityId
      )

      const nextActivity = preferredActivity ||
        (currentSelectionExists
          ? latestActivities.find(
              (item) => item.activity_id === selectedActivityId
            )
          : latestActivities[0])

      if (nextActivity) {
        await loadPracticeActivity(nextActivity.activity_id)
      } else {
        setSelectedActivityId(null)
        setActivityDetail(null)
        setPracticeAttempts([])
      }
    } catch (error) {
      console.error('Practice API error:', error)

      setPracticeError(
        error.message.includes('Failed to fetch')
          ? 'Unable to connect to WorkMate AI. Check that the backend server is running.'
          : error.message
      )
    } finally {
      setPracticeLoading(false)
    }
  }

  const handleStartLearning = async (objective) => {
    if (!objective?.objective_id || generatingObjectiveId !== null) {
      return
    }

    setGeneratingObjectiveId(objective.objective_id)
    setObjectiveActionMessage('')
    setPracticeError('')

    try {
      const response = await fetch(
        `${API_URL}/employees/${EMPLOYEE_ID}/objectives/${objective.objective_id}/activities/generate`,
        { method: 'POST' }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail || 'Unable to start this learning activity.'
        )
      }

      if (result.status !== 'success' || !result.data) {
        throw new Error('The learning activity response was invalid.')
      }

      const data = result.data

      if (data.status === 'Action Required') {
        setObjectiveActionMessage(
          data.message || 'Complete the recommended step before starting this lesson.'
        )
        await fetchLearningPath()
        return
      }

      if (!data.activity_id) {
        throw new Error(
          'The activity was returned without an activity ID.'
        )
      }

      await fetchPracticeData(data.activity_id)

      setActivePage('Practice')
      setMobileMenu(false)
      await fetchLearningPath()

      setObjectiveActionMessage(
        data.message || 'Your learning activity is ready.'
      )
    } catch (error) {
      console.error('Start Learning error:', error)
      setObjectiveActionMessage(error.message)
    } finally {
      setGeneratingObjectiveId(null)
    }
  }
  const fetchProgressData = async () => {
    setProgressLoading(true)
    setProgressError('')

    try {
      const [summaryResponse, historyResponse] = await Promise.all([
        fetch(`${API_URL}/employees/${EMPLOYEE_ID}/practice-summary`),
        fetch(`${API_URL}/employees/${EMPLOYEE_ID}/practice-history`),
      ])

      const summaryResult = await summaryResponse.json()
      const historyResult = await historyResponse.json()

      if (!summaryResponse.ok) {
        throw new Error(
          summaryResult.detail || 'Unable to retrieve progress summary.'
        )
      }

      if (!historyResponse.ok) {
        throw new Error(
          historyResult.detail || 'Unable to retrieve practice history.'
        )
      }

      setPracticeSummary(summaryResult.data || null)

      const history =
        historyResult.attempts ||
        historyResult.history ||
        historyResult.data?.attempts ||
        historyResult.data ||
        []

      setProgressAttempts(Array.isArray(history) ? history : [])

      if (!learningData) {
        await fetchLearningPath()
      }
    } catch (error) {
      console.error('Progress API error:', error)
      setProgressError(error.message)
    } finally {
      setProgressLoading(false)
    }
  }

  // --------------------------------------------------
  // NAVIGATION
  // --------------------------------------------------

  const openMentor = () => {
    setMentorOpen(true)
    setActivePage('AI Mentor')
    setMobileMenu(false)
  }

  const selectPage = (page) => {
    if (page === 'AI Mentor') {
      openMentor()
      return
    }

    setActivePage(page)
    setMobileMenu(false)

    if (page === 'Learning Paths' && !learningData && !learningLoading) {
      fetchLearningPath()
    }

    if (page === 'Practice' && !practiceLoaded && !practiceLoading) {
      fetchPracticeData()
    }

    if (page === 'My Progress') {
      fetchProgressData()
    }
  }

  // --------------------------------------------------
  // AI MENTOR MODE SELECTION
  // --------------------------------------------------

  const switchMentorMode = (mode) => {
    if (loading || !['company', 'technical'].includes(mode)) {
      return
    }

    setMentorMode(mode)
    setQuestion('')
  }

  // --------------------------------------------------
  // AI MENTOR API CONNECTION
  // --------------------------------------------------

  const sendQuestion = async (event) => {
    event.preventDefault()

    const currentQuestion = question.trim()

    if (!currentQuestion || loading) return

    // Capture the selected mode and its history before the request.
    // This prevents a response from being added to the wrong conversation.
    const currentMode = mentorMode
    const currentHistory = [...mentorConversations[currentMode].chatHistory]

    const endpoint =
      currentMode === 'technical'
        ? `${API_URL}/technical-mentor`
        : `${API_URL}/chat`

    setQuestion('')

    // Add the user's message to the selected mode's conversation.
    setMentorConversations((previous) => ({
      ...previous,
      [currentMode]: {
        ...previous[currentMode],
        messages: [
          ...previous[currentMode].messages,
          {
            text: currentQuestion,
            sender: 'user',
          },
        ],
      },
    }))

    setLoading(true)

    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: currentQuestion,
          chat_history: currentHistory,
        }),
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail || 'The AI Mentor request failed.'
        )
      }

      const assistantMessage = {
        text: result.answer,
        sender: 'assistant',
        sourcePages:
          currentMode === 'company'
            ? result.source_pages || []
            : [],
        answerable:
          currentMode === 'company'
            ? result.answerable
            : null,
        status: result.status,
        reason: result.reason,
      }

      // Save the assistant response and both messages in the correct history.
      setMentorConversations((previous) => ({
        ...previous,
        [currentMode]: {
          ...previous[currentMode],
          messages: [
            ...previous[currentMode].messages,
            assistantMessage,
          ],
          chatHistory: [
            ...previous[currentMode].chatHistory,
            {
              role: 'user',
              content: currentQuestion,
            },
            {
              role: 'assistant',
              content: result.answer,
            },
          ],
        },
      }))
            // Persist the successful exchange in SQLite.
      try {
        const saveResponse = await fetch(
          `${API_URL}/employees/${EMPLOYEE_ID}/conversations/${currentMode}/messages`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              question: currentQuestion,
              answer: result.answer,
              metadata: {
                sourcePages: assistantMessage.sourcePages,
                answerable: assistantMessage.answerable,
                status: assistantMessage.status,
                reason: assistantMessage.reason,
              },
            }),
          }
        )

        if (!saveResponse.ok) {
          console.error(
            'Conversation save failed:',
            await saveResponse.text()
          )
        }
      } catch (saveError) {
        console.error('Conversation persistence error:', saveError)
      }
    } catch (error) {
      console.error('AI Mentor API error:', error)

      const errorMessage = error.message.includes('Failed to fetch')
        ? 'Unable to connect to WorkMate AI. Please check that the backend server is running.'
        : error.message

      setMentorConversations((previous) => ({
        ...previous,
        [currentMode]: {
          ...previous[currentMode],
          messages: [
            ...previous[currentMode].messages,
            {
              text: errorMessage,
              sender: 'assistant',
              isError: true,
            },
          ],
        },
      }))
    } finally {
      setLoading(false)
    }
  }

  // --------------------------------------------------
  // SUBMIT PRACTICE ANSWER
  // --------------------------------------------------

  const submitPracticeAnswer = async (event) => {
    event.preventDefault()

    const cleanAnswer = practiceAnswer.trim()

    if (
      !cleanAnswer ||
      !selectedActivityId ||
      practiceSubmitting ||
      !activityDetail
    ) {
      return
    }

    setPracticeSubmitting(true)
    setPracticeError('')

    try {
      const response = await fetch(
        `${API_URL}/employees/${EMPLOYEE_ID}/activities/${selectedActivityId}/answers`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question_index: selectedQuestionIndex + 1,
            answer: cleanAnswer,
          }),
        }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to submit your answer.')
      }

      setPracticeAnswer('')

      await loadPracticeActivity(selectedActivityId)
      await fetchPracticeSummary()
    } catch (error) {
      console.error('Practice submission error:', error)
      setPracticeError(error.message)
    } finally {
      setPracticeSubmitting(false)
    }
  }

  // --------------------------------------------------
  // MANUALLY EVALUATE PRACTICE ANSWER
  // --------------------------------------------------

  const evaluatePracticeAttempt = async (attemptId) => {
    if (evaluatingAttemptId !== null) return

    setEvaluatingAttemptId(attemptId)
    setPracticeError('')

    try {
      const response = await fetch(
        `${API_URL}/employees/${EMPLOYEE_ID}/practice-attempts/${attemptId}/evaluate`,
        {
          method: 'POST',
        }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail || 'Unable to evaluate this practice answer.'
        )
      }

      await loadPracticeActivity(selectedActivityId)
      await fetchPracticeSummary()
    } catch (error) {
      console.error('Practice evaluation error:', error)
      setPracticeError(error.message)
    } finally {
      setEvaluatingAttemptId(null)
    }
  }

  const filteredActivities = activities.filter((activity) =>
    `${activity.title} ${activity.description}`
      .toLowerCase()
      .includes(search.toLowerCase())
  )

  const learningPaths = learningData?.learning_paths || []
  const employee = learningData?.employee

  const pythonPath = learningPaths.find((path) =>
    path.skill_name.toLowerCase().includes('python')
  )

  const mlPath = learningPaths.find((path) =>
    path.skill_name.toLowerCase().includes('machine learning')
  )

  const activeSkillCount = learningPaths.length

  const completedObjectiveCount = learningPaths.reduce(
    (total, path) =>
      total +
      path.objectives.filter(
        (objective) => objective.status === 'Completed'
      ).length,
    0
  )

  const totalObjectiveCount = learningPaths.reduce(
    (total, path) => total + path.objectives.length,
    0
  )

  const recommendedObjectives = learningPaths
    .map((path) => ({
      skillName: path.skill_name,
      objective: path.recommended_next_objective,
    }))
    .filter((item) => item.objective)

  const mentorSuggestions =
    mentorMode === 'company'
      ? [
          'What does the employee handbook say about leave?',
          'How do I request access to a system?',
          'What does the handbook say about onboarding?',
        ]
      : [
          'Explain Python variables',
          'Help me understand Machine Learning',
          'Show me a simple Python loop',
        ]

  return (
    <div className="app-shell">
      {mobileMenu && (
        <button
          className="mobile-overlay"
          aria-label="Close navigation"
          onClick={() => setMobileMenu(false)}
        />
      )}

      <aside className={`sidebar ${mobileMenu ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-icon"><Brain size={23} /></div>
          <div>
            <h2>WorkMate<span>AI</span></h2>
            <p>LEARN. GROW. EXCEL.</p>
          </div>
          <button
            className="mobile-close"
            onClick={() => setMobileMenu(false)}
            aria-label="Close menu"
          >
            <X size={20} />
          </button>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="navigation">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${activePage === label ? 'active' : ''}`}
              onClick={() => selectPage(label)}
            >
              <Icon size={19} />
              <span>{label}</span>
              {label === 'AI Mentor' && <span className="nav-new">AI</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="help-card">
            <div className="help-icon"><Sparkles size={19} /></div>
            <h3>Keep growing!</h3>
            <p>Small learning steps lead to big achievements.</p>
            <button onClick={openMentor}>
              Ask your mentor <ArrowUpRight size={15} />
            </button>
          </div>

          <div className="profile-mini">
            <div className="avatar">
              {employee?.name
                ? employee.name.split(' ').map((part) => part[0]).join('')
                : 'AM'}
            </div>
            <div className="profile-info">
              <strong>{employee?.name || 'Alex Morgan'}</strong>
              <span>{employee?.job_role || 'Software Developer'}</span>
            </div>
            <button className="profile-more" aria-label="Profile options">
              •••
            </button>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <button
            className="mobile-menu-button"
            onClick={() => setMobileMenu(true)}
            aria-label="Open navigation"
          >
            <Menu size={22} />
          </button>

          <div className="breadcrumb">
            Workspace <ChevronRight size={15} />
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-actions">
            <div className="top-date">Your learning workspace</div>
            <button className="notification-button" aria-label="Notifications">
              <Bell size={19} />
              <span />
            </button>
            <div className="avatar top-avatar">AM</div>
          </div>
        </header>

        {/* OVERVIEW */}

        {activePage === 'Overview' && (
          <div className="dashboard">
            <section className="welcome-section">
              <div>
                <div className="eyebrow">
                  <Sparkles size={15} />
                  YOUR PERSONAL LEARNING SPACE
                </div>
                <h1>
                  Welcome back, {employee?.name?.split(' ')[0] || 'Alex'} <span>👋</span>
                </h1>
                <p>
                  Keep building your skills. Your next opportunity starts
                  with what you learn today.
                </p>
              </div>

              <button className="mentor-primary" onClick={openMentor}>
                <MessageCircle size={18} />
                Talk to AI Mentor
              </button>
            </section>

            <section className="stats-grid">
              <div className="stat-card">
                <div className="stat-top">
                  <span>Learning goals</span>
                  <div className="stat-icon orange"><Flame size={20} /></div>
                </div>
                <div className="stat-value">
                  {learningData?.total_learning_goals ?? '—'}
                  <small> goals</small>
                </div>
                <p>Goals from your employee profile</p>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <span>Active skills</span>
                  <div className="stat-icon purple"><GraduationCap size={20} /></div>
                </div>
                <div className="stat-value">
                  {learningData ? activeSkillCount : '—'}
                  <small> skills</small>
                </div>
                <p>Matched to your learning goals</p>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <span>Completed objectives</span>
                  <div className="stat-icon blue"><BookOpen size={20} /></div>
                </div>
                <div className="stat-value">
                  {learningData ? completedObjectiveCount : '—'}
                  <small> / {learningData ? totalObjectiveCount : '—'}</small>
                </div>
                <p>Recorded learning completion</p>
              </div>

              <div className="stat-card">
                <div className="stat-top">
                  <span>Learning goals matched</span>
                  <div className="stat-icon green"><Award size={20} /></div>
                </div>
                <div className="stat-value">
                  {learningData?.matched_skills ?? '—'}
                  <small> matched</small>
                </div>
                <p>Available skills in your learning catalogue</p>
              </div>
            </section>

            <section className="content-grid">
              <div className="panel learning-panel">
                <div className="panel-heading">
                  <div>
                    <span className="section-kicker">YOUR DEVELOPMENT</span>
                    <h2>Continue learning</h2>
                  </div>
                  <button
                    className="text-link"
                    onClick={() => selectPage('Learning Paths')}
                  >
                    View all <ChevronRight size={16} />
                  </button>
                </div>

                {learningLoading && !learningData && (
                  <p className="learning-empty">Loading your learning paths...</p>
                )}

                {learningError && !learningData && (
                  <div className="inline-error">
                    <AlertCircle size={17} />
                    <span>{learningError}</span>
                    <button onClick={fetchLearningPath}>Retry</button>
                  </div>
                )}

                {learningData && (
                  <>
                    {[pythonPath, mlPath].filter(Boolean).map((path) => {
                      const recommended = path.recommended_next_objective

                      return (
                        <div className="learning-card" key={path.skill_id}>
                          <div className={`learning-icon ${
                            path.skill_name.toLowerCase().includes('python')
                              ? 'python-icon'
                              : 'ml-icon'
                          }`}>
                            {path.skill_name.toLowerCase().includes('python')
                              ? 'Py'
                              : <Brain size={23} />}
                          </div>

                          <div className="learning-details">
                            <div className="learning-title-row">
                              <h3>{path.skill_name}</h3>
                              {recommended && (
                                <StatusBadge status={recommended.learning_status} />
                              )}
                            </div>
                            <p>
                              {recommended?.objective_name ||
                                'No objective currently recommended'}
                            </p>
                            <div className="progress-track">
                              <div
                                className="progress-fill python-fill"
                                style={{
                                  width: `${
                                    path.total_objectives
                                      ? path.objectives.filter(
                                          (item) => item.status === 'Completed'
                                        ).length / path.total_objectives * 100
                                      : 0
                                  }%`,
                                }}
                              />
                            </div>
                            <div className="progress-caption">
                              <span>
                                {path.objectives.filter(
                                  (item) => item.status === 'Completed'
                                ).length} of {path.total_objectives} completed
                              </span>
                              <span>
                                {path.proficiency?.status || 'Not evaluated'}
                              </span>
                            </div>
                          </div>

                          <button
                            className="circle-action"
                            aria-label={`View ${path.skill_name} learning path`}
                            onClick={() => selectPage('Learning Paths')}
                          >
                            <Play size={17} />
                          </button>
                        </div>
                      )
                    })}
                  </>
                )}

                {learningData && recommendedObjectives.length > 0 && (
                  <div className="next-step">
                    <div className="next-step-icon"><Target size={20} /></div>
                    <div>
                      <strong>Your recommended next steps</strong>
                      {recommendedObjectives.map((item) => (
                        <p key={item.objective.objective_id}>
                          {item.skillName}: {item.objective.objective_name}
                        </p>
                      ))}
                    </div>
                    <ChevronRight size={19} />
                  </div>
                )}
              </div>

              <div className="panel mentor-panel">
                <div className="mentor-illustration">
                  <div className="mentor-orbit orbit-one" />
                  <div className="mentor-orbit orbit-two" />
                  <div className="mentor-brain"><Brain size={48} /></div>
                  <Sparkles className="sparkle sparkle-one" size={19} />
                  <Sparkles className="sparkle sparkle-two" size={15} />
                </div>

                <span className="section-kicker">YOUR AI COMPANION</span>
                <h2>Meet your AI Mentor</h2>
                <p>
                  Get help understanding company knowledge, learn new
                  concepts and practice your skills with your personal
                  AI mentor.
                </p>

                <button
                  className="mentor-primary full-button"
                  onClick={openMentor}
                >
                  Start a conversation <ArrowUpRight size={17} />
                </button>

                <div className="mentor-feature">
                  <CheckCircle2 size={16} />
                  Answers grounded in company knowledge
                </div>
                <div className="mentor-feature">
                  <CheckCircle2 size={16} />
                  Personalized learning guidance
                </div>
              </div>
            </section>

            <section className="panel activity-panel">
              <div className="panel-heading">
                <div>
                  <span className="section-kicker">YOUR JOURNEY</span>
                  <h2>Recent activity</h2>
                </div>

                <div className="activity-search">
                  <Search size={16} />
                  <input
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder="Search activity"
                    aria-label="Search activity"
                  />
                </div>
              </div>

              <div className="activity-list">
                {filteredActivities.length ? (
                  filteredActivities.map((activity) => {
                    const Icon = activity.icon

                    return (
                      <div className="activity-row" key={activity.title}>
                        <div className={`activity-icon ${activity.color}`}>
                          <Icon size={19} />
                        </div>
                        <div className="activity-info">
                          <strong>{activity.title}</strong>
                          <span>{activity.description}</span>
                        </div>
                        <span className="activity-time">{activity.time}</span>
                      </div>
                    )
                  })
                ) : (
                  <p className="empty-search">No matching activities found.</p>
                )}
              </div>
            </section>

            <footer className="dashboard-footer">
              <span>WorkMate AI · Your growth, guided by intelligence.</span>
              <span>Learn continuously. Grow confidently.</span>
            </footer>
          </div>
        )}

        {/* LEARNING PATHS */}

        {activePage === 'Learning Paths' && (
          <div className="dashboard learning-paths-page">
            <section className="welcome-section">
              <div>
                <div className="eyebrow">
                  <BookOpen size={15} />
                  PERSONALIZED DEVELOPMENT
                </div>
                <h1>My Learning Paths</h1>
                <p>
                  Your learning roadmap is generated from your goals,
                  existing progress, prerequisites and assessment evidence.
                </p>
              </div>

              <button
                className="mentor-primary refresh-button"
                onClick={fetchLearningPath}
                disabled={learningLoading}
              >
                <RefreshCw
                  size={16}
                  className={learningLoading ? 'refresh-spinning' : ''}
                />
                {learningLoading ? 'Refreshing...' : 'Refresh paths'}
              </button>
            </section>

            {learningData && (
              <section className="learner-summary panel">
                <div className="learner-avatar">
                  {employee?.name
                    ? employee.name.split(' ').map((part) => part[0]).join('')
                    : 'AM'}
                </div>
                <div className="learner-info">
                  <h2>{employee?.name}</h2>
                  <p>{employee?.job_role} · {employee?.experience_level}</p>
                  <div className="goal-tags">
                    {(learningData.learning_goals || []).map((goal) => (
                      <span key={goal}>{goal}</span>
                    ))}
                  </div>
                </div>
                <div className="learner-stat">
                  <strong>{learningData.total_learning_goals}</strong>
                  <span>Learning goals</span>
                </div>
                <div className="learner-stat">
                  <strong>{learningData.matched_skills}</strong>
                  <span>Matched skills</span>
                </div>
              </section>
            )}

            {learningLoading && !learningData && (
              <div className="panel loading-panel">
                <RefreshCw size={22} className="refresh-spinning" />
                <h2>Generating your learning paths</h2>
                <p>Retrieving your goals, progress and assessment evidence...</p>
              </div>
            )}

            {learningError && (
              <div className="panel learning-error">
                <AlertCircle size={22} />
                <div>
                  <h3>Unable to load learning paths</h3>
                  <p>{learningError}</p>
                  <button className="text-link" onClick={fetchLearningPath}>
                    Try again <RefreshCw size={14} />
                  </button>
                </div>
              </div>
            )}

            {learningData && (
              <>
                <div className="learning-overview-heading">
                  <div>
                    <span className="section-kicker">YOUR ROADMAP</span>
                    <h2>Skill development paths</h2>
                  </div>
                  <span className="path-count">
                    {learningPaths.length} paths available
                  </span>
                </div>

                {learningPaths.length > 0 ? (
                  <div className="learning-path-list">
                    {learningPaths.map((path) => (
                      <LearningPathCard key={path.skill_id} path={path} onStartLearning={handleStartLearning} generatingObjectiveId={generatingObjectiveId} objectiveActionMessage={objectiveActionMessage} />
                    ))}
                  </div>
                ) : (
                  <div className="panel empty-learning">
                    <BookOpen size={28} />
                    <h3>No matching learning paths found</h3>
                    <p>
                      Your current learning goals do not match skills in
                      the available learning catalogue.
                    </p>
                  </div>
                )}

                {learningData.unavailable_goals?.length > 0 && (
                  <div className="panel unavailable-goals">
                    <h3>Goals not yet available</h3>
                    <p>
                      These goals do not currently match a skill in the
                      learning catalogue:
                    </p>
                    <div className="goal-tags">
                      {learningData.unavailable_goals.map((goal) => (
                        <span key={goal}>{goal}</span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}

            <footer className="dashboard-footer">
              <span>WorkMate AI · Adaptive learning roadmap</span>
              <span>Assessment evidence and completion are tracked separately.</span>
            </footer>
          </div>
        )}

        {/* PRACTICE */}

        {activePage === 'Practice' && (
          <PracticePage
            activities={practiceActivities}
            selectedActivity={practiceActivities.find(
              (item) => item.activity_id === selectedActivityId
            )}
            activityDetail={activityDetail}
            attempts={practiceAttempts}
            summary={practiceSummary}
            loading={practiceLoading}
            detailLoading={practiceDetailLoading}
            error={practiceError}
            selectedQuestionIndex={selectedQuestionIndex}
            setSelectedQuestionIndex={setSelectedQuestionIndex}
            answer={practiceAnswer}
            setAnswer={setPracticeAnswer}
            submitting={practiceSubmitting}
            evaluatingAttemptId={evaluatingAttemptId}
            onSelectActivity={loadPracticeActivity}
            onSubmitAnswer={submitPracticeAnswer}
            onEvaluate={evaluatePracticeAttempt}
            onRefresh={fetchPracticeData}
          />
        )}

        {/* MY PROGRESS */}

        {activePage === 'My Progress' && (
          <ProgressPage
            summary={practiceSummary}
            learningData={learningData}
            attempts={progressAttempts}
            loading={progressLoading}
            error={progressError}
            onRefresh={fetchProgressData}
          />
        )}
      </main>

      {/* AI MENTOR MODAL */}

      {mentorOpen && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!loading) setMentorOpen(false)
          }}
        >
          <section
            className="mentor-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="modal-header">
              <div className="modal-brand">
                <div className="modal-brain"><Brain size={22} /></div>
                <div>
                  <strong>WorkMate AI Mentor</strong>
                  <span>
                    <span className="online-dot" />
                    Your learning companion
                  </span>
                </div>
              </div>

              <button
                className="modal-close"
                onClick={() => {
                  if (!loading) setMentorOpen(false)
                }}
                aria-label="Close mentor"
                disabled={loading || !conversationsLoaded}
              >
                <X size={21} />
              </button>
            </div>

            {/* MENTOR MODE SELECTOR */}

            <div
              className="mentor-mode-selector"
              style={{
                display: 'flex',
                gap: '10px',
                padding: '14px 20px',
                borderBottom: '1px solid var(--border-color, #e8eaf0)',
              }}
            >
              <button
                type="button"
                onClick={() => switchMentorMode('company')}
                disabled={loading}
                aria-pressed={mentorMode === 'company'}
                style={{
                  flex: 1,
                  padding: '11px 12px',
                  borderRadius: '10px',
                  border: mentorMode === 'company'
                    ? '1px solid #6658d3'
                    : '1px solid #e1e4eb',
                  background: mentorMode === 'company'
                    ? '#f0edff'
                    : '#ffffff',
                  color: mentorMode === 'company'
                    ? '#5142b8'
                    : '#5f6472',
                  fontWeight: 600,
                  cursor: loading ? 'not-allowed' : 'pointer',
                  opacity: loading ? 0.65 : 1,
                }}
              >
                <BookOpen
                  size={16}
                  style={{
                    verticalAlign: 'middle',
                    marginRight: '7px',
                  }}
                />
                Company Knowledge
              </button>

              <button
                type="button"
                onClick={() => switchMentorMode('technical')}
                disabled={loading}
                aria-pressed={mentorMode === 'technical'}
                style={{
                  flex: 1,
                  padding: '11px 12px',
                  borderRadius: '10px',
                  border: mentorMode === 'technical'
                    ? '1px solid #3478c7'
                    : '1px solid #e1e4eb',
                  background: mentorMode === 'technical'
                    ? '#eaf3ff'
                    : '#ffffff',
                  color: mentorMode === 'technical'
                    ? '#245f9f'
                    : '#5f6472',
                  fontWeight: 600,
                  cursor: loading ? 'not-allowed' : 'pointer',
                  opacity: loading ? 0.65 : 1,
                }}
              >
                <Brain
                  size={16}
                  style={{
                    verticalAlign: 'middle',
                    marginRight: '7px',
                  }}
                />
                Technical Learning
              </button>
            </div>

            <div className="chat-content">
              <div className="mentor-greeting">
                <div className="greeting-icon">
                  {mentorMode === 'company'
                    ? <BookOpen size={23} />
                    : <GraduationCap size={23} />}
                </div>

                <h3>
                  Hi {employee?.name?.split(' ')[0] || 'Alex'}!{' '}
                  {mentorMode === 'company'
                    ? 'What would you like to know about your organization?'
                    : 'What would you like to learn today?'}
                </h3>

                <p>
                  {mentorMode === 'company'
                    ? 'Ask about company policies, processes and organizational information. Answers are based on centrally provided company documents.'
                    : 'Learn Python, Machine Learning, DSA, databases and programming concepts with step-by-step explanations and examples.'}
                </p>
              </div>

              {messages.map((message, index) => (
                <div key={`${mentorMode}-${index}`}>
                  <div
                    className={`chat-message ${message.sender} ${
                      message.isError ? 'chat-error' : ''
                    }`}
                  >
  {message.sender === 'assistant' && !message.isError ? (
    <div className="chat-message-content">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>
        {message.text}
      </ReactMarkdown>
    </div>
  ) : (
    message.text
  )}
</div>

                  {mentorMode === 'company' &&
                    message.sender === 'assistant' &&
                    message.sourcePages?.length > 0 && (
                      <div className="source-pages">
                        <BookOpen size={13} />
                        Handbook source:{' '}
                        {message.sourcePages
                          .map((page) => `Page ${page}`)
                          .join(', ')}
                      </div>
                    )}

                  {mentorMode === 'company' &&
                    message.sender === 'assistant' &&
                    message.answerable === true && (
                      <div className="answer-status">
                        <CheckCircle2 size={13} />
                        Supported by handbook evidence
                      </div>
                    )}

                  {mentorMode === 'company' &&
                    message.sender === 'assistant' &&
                    message.answerable === false && (
                      <div className="answer-status">
                        Handbook evidence was insufficient
                      </div>
                    )}
                </div>
              ))}

              {loading && (
                <div className="chat-message assistant">
                  <span className="loading-indicator">
                    {mentorMode === 'company'
                      ? 'Searching the employee handbook and preparing your answer...'
                      : 'Preparing a step-by-step technical explanation...'}
                  </span>
                </div>
              )}

              {messages.length === 0 && (
                <>
                  <div className="suggestion-label">TRY ASKING</div>
                  <div className="suggestions">
                    {mentorSuggestions.map((suggestion) => (
                      <button
                        key={suggestion}
                        onClick={() => setQuestion(suggestion)}
                        disabled={loading}
                      >
                        {suggestion} <ChevronRight size={15} />
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>

            <form className="chat-input-area" onSubmit={sendQuestion}>
              <input
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder={
                  mentorMode === 'company'
                    ? 'Ask about company policies and procedures...'
                    : 'Ask about Python, Machine Learning, DSA...'
                }
                aria-label="Message your mentor"
                disabled={loading}
              />
              <button
                type="submit"
                aria-label="Send message"
                disabled={loading || !conversationsLoaded || !question.trim()}
              >
                <Send size={19} />
              </button>
            </form>

            <p className="chat-disclaimer">
              {mentorMode === 'company'
                ? 'Company Knowledge answers are grounded in centrally provided company documents. If the documents do not specify something, the mentor will say so.'
                : 'Technical Learning provides general educational explanations. It is not a source of company policy or internal procedures.'}
            </p>
          </section>
        </div>
      )}
    </div>
  )
}

export default App


