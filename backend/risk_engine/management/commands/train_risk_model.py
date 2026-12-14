from django.core.management.base import BaseCommand, CommandError

from risk_engine.ml import train_model


class Command(BaseCommand):
    help = "Train and temporally evaluate the academic-failure classifier."

    def handle(self, *args, **options):
        try:
            metadata = train_model()
        except (RuntimeError, ValueError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(
            "Saved model using "
            f"{metadata['training_examples']} records across {len(metadata['training_cohorts'])} "
            f"cohorts; holdout recall={metadata['holdout_recall']:.3f}, "
            f"precision={metadata['holdout_precision']:.3f}."
        ))
